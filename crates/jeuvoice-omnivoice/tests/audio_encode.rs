//! HuBERT encoder against the Python reference (plan Phase 4, Task 4).
//!
//!   scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels --release --test audio_encode -- --ignored --nocapture --test-threads 1
#![cfg(feature = "cuda-kernels")]

use std::collections::HashMap;

use jeuvoice_gpu::blas::Blas;
use jeuvoice_gpu::{Arena, Gpu, Tensor};
use jeuvoice_omnivoice::audio_encode::hubert_encoder_with_taps;
use jeuvoice_omnivoice::audio_encode_weights::EncoderWeights;
use jeuvoice_omnivoice::config::{default_cache_root, model_dir};

fn reference(path: &str) -> HashMap<String, Vec<f32>> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let tensors = safetensors::SafeTensors::deserialize(&bytes).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = HashMap::new();
    for name in tensors.names() {
        let t = tensors.tensor(name).unwrap();
        let v: Vec<f32> = match t.dtype() {
            safetensors::Dtype::F32 => t.data().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            safetensors::Dtype::I32 => t.data().chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32).collect(),
            other => panic!("{name}: {other:?}"),
        };
        out.insert(name.to_string(), v);
    }
    out
}

fn fixture() -> HashMap<String, Vec<f32>> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/reference/omnivoice/audio/s1.encoder.f32.safetensors");
    reference(path.to_str().unwrap())
}

fn weights() -> (Gpu, Blas, EncoderWeights) {
    let gpu = Gpu::open(0).unwrap();
    let blas = Blas::load(&gpu).unwrap();
    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).unwrap();
    let w = EncoderWeights::load(&gpu, &dir).unwrap();
    (gpu, blas, w)
}

#[test]
#[ignore = "needs the GPU, the audio tokenizer and the encoder fixture"]
fn position_conv_matches_the_reference() {
    use jeuvoice_gpu::ops::posconv_depthwise;
    use jeuvoice_gpu::{ArenaPlan, DType};

    let (gpu, _, w) = weights();
    let r = fixture();
    let input: Vec<half::f16> = r["hubert_input"].iter().map(|&v| half::f16::from_f32(v)).collect();
    let mut xc = vec![half::f16::from_f32(0.0); 768 * 372];
    for t in 0..372 {
        for c in 0..768 {
            xc[c * 372 + t] = input[t * 768 + c];
        }
    }
    let wf = w.arena.download::<half::f16>(&gpu, w.get("semantic_model.encoder.pos_conv_embed.conv.weight_folded")).unwrap();
    let wb = w.arena.download::<half::f16>(&gpu, w.get("semantic_model.encoder.pos_conv_embed.conv.bias")).unwrap();
    let mut plan = ArenaPlan::new();
    let tx = plan.add(DType::F16, &[768, 372]);
    let tw = plan.add(DType::F16, &[768, 48, 128]);
    let tb = plan.add(DType::F16, &[768]);
    let out = plan.add(DType::F16, &[768, 372]);
    let arena = Arena::new(&gpu, &plan).unwrap();
    arena.upload(&gpu, &tx, &xc).unwrap();
    arena.upload(&gpu, &tw, &wf).unwrap();
    arena.upload(&gpu, &tb, &wb).unwrap();
    posconv_depthwise(&gpu, &arena, &tx, &tw, &tb, &out, 768, 372, 48, 128, 64).unwrap();
    let got = arena.download::<half::f16>(&gpu, &out).unwrap();
    // The fixture is contiguous, so the key is time-major `[T, C]`.
    let want = &r["hubert_pos_conv"];
    let max = (0..768)
        .flat_map(|c| (0..372).map(move |p| (c, p)))
        .map(|(c, p)| (got[c * 372 + p].to_f32() - want[p * 768 + c]).abs())
        .fold(0.0f32, f32::max);
    let peak = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    eprintln!("posconv max {max:.6} against peak {peak:.6}");
    assert!(max < 0.001 * peak, "posconv max {max} against peak {peak}");
}

#[test]
#[ignore = "needs the GPU, the audio tokenizer and the encoder fixture"]
fn semantic_features_and_encoder_match_the_reference() {
    use jeuvoice_omnivoice::audio_encode::{encoder_semantic, hubert_encoder_with_taps};

    let (gpu, blas, w) = weights();
    let r = fixture();
    let input: Vec<half::f16> = r["hubert_input"].iter().map(|&v| half::f16::from_f32(v)).collect();
    let out = hubert_encoder_with_taps(&gpu, &blas, &w, &input, &mut |_, _, _| {}).unwrap();
    let want_sem = &r["semantic_features"];
    let max = out.semantic.iter().zip(want_sem).map(|(a, b)| (a.to_f32() - b).abs()).fold(0.0f32, f32::max);
    let sem_peak = want_sem.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    eprintln!("semantic features max {max:.6} against peak {sem_peak:.6}");
    assert!(max < 0.01 * sem_peak, "semantic features max {max} against peak {sem_peak}");
    drop(out);

    let sem: Vec<half::f16> = want_sem.iter().map(|&v| half::f16::from_f32(v)).collect();
    let y = encoder_semantic(&gpu, &blas, &w, &sem).unwrap();
    let want = &r["encoder_semantic"];
    let t = y.len() / 768;
    // Our output is channels-first `[C, t]`; the fixture is contiguous `[1, 768, 186]`.
    let max = (0..768)
        .flat_map(|c| (0..t).map(move |p| (c, p)))
        .map(|(c, p)| (y[c * t + p].to_f32() - want[c * t + p]).abs())
        .fold(0.0f32, f32::max);
    let peak = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    eprintln!("encoder_semantic max {max:.6} against peak {peak:.6}");
    assert!(max < 0.02 * peak, "encoder_semantic max {max} against peak {peak}");
}

#[test]
#[ignore = "needs the GPU, the audio tokenizer and the encoder fixture"]
fn hubert_features_match_the_reference() {
    use jeuvoice_omnivoice::audio_encode::hubert_features;
    let (gpu, blas, w) = weights();
    let r = fixture();
    let started = std::time::Instant::now();
    let got = hubert_features(&gpu, &blas, &w, &r["wave16"]).unwrap();
    eprintln!("hubert features: {} values in {:.2} s", got.len(), started.elapsed().as_secs_f64());
    let want = &r["hubert_input"];
    let max = got.iter().zip(want).map(|(a, b)| (a.to_f32() - b).abs()).fold(0.0f32, f32::max);
    let peak = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    eprintln!("hubert features max {max:.6} against peak {peak:.6}");
    assert!(max < 0.01 * peak, "hubert features max {max} against peak {peak}");
}

#[test]
#[ignore = "needs the GPU, the audio tokenizer and the encoder fixture"]
fn encode_wav_matches_the_prompt_tokens() {
    use jeuvoice_omnivoice::audio_encode::encode_wav;
    let (gpu, blas, w) = weights();
    let r = fixture();
    let started = std::time::Instant::now();
    let ids = encode_wav(&gpu, &blas, &w, &r["wave"], &r["wave16"]).unwrap();
    eprintln!("encode_wav: {} ids in {:.2} s", ids.len(), started.elapsed().as_secs_f64());
    let want = &r["codes"];
    let share = |got: &[i32]| got.iter().zip(want).filter(|(a, b)| **a == **b as i32).count();
    let same = share(&ids);
    eprintln!("encode_wav: {same}/{} ids equal ({:.2}%)", ids.len(), 100.0 * same as f32 / ids.len() as f32);

    // Isolate the two feature paths: acoustic alone, semantic alone.
    use jeuvoice_omnivoice::audio_encode::{acoustic_encoder, encoder_semantic, fc, hubert_encoder_with_taps, hubert_features, rvq_encode};
    let f_ac: Vec<half::f16> = r["acoustic_encoder"].iter().map(|&v| half::f16::from_f32(v)).collect();
    let f_sem: Vec<half::f16> = r["encoder_semantic"].iter().map(|&v| half::f16::from_f32(v)).collect();
    let ac: Vec<half::f16> = acoustic_encoder(&gpu, &blas, &w, &r["wave"]).unwrap().into_iter().map(half::f16::from_f32).collect();
    let hf = hubert_features(&gpu, &blas, &w, &r["wave16"]).unwrap();
    let hub = hubert_encoder_with_taps(&gpu, &blas, &w, &hf, &mut |_, _, _| {}).unwrap();
    let se = encoder_semantic(&gpu, &blas, &w, &hub.semantic).unwrap();
    let a_only = rvq_encode(&gpu, &blas, &w, &fc(&gpu, &blas, &w, &ac, &f_sem).unwrap()).unwrap();
    let s_only = rvq_encode(&gpu, &blas, &w, &fc(&gpu, &blas, &w, &f_ac, &se).unwrap()).unwrap();
    eprintln!("acoustic path only: {}/{} ({:.2}%)", share(&a_only), ids.len(), 100.0 * share(&a_only) as f32 / ids.len() as f32);
    eprintln!("semantic path only: {}/{} ({:.2}%)", share(&s_only), ids.len(), 100.0 * share(&s_only) as f32 / ids.len() as f32);

    // The engine resamples with torchaudio. Check the port against its 16 kHz fixture, then run
    // the whole encode with it.
    let w24 = jeuvoice_core::audio::Audio { samples: r["wave"].clone(), rate: 24_000 };
    let w16 = jeuvoice_core::audio::resample_sinc(&w24, 16_000).samples;
    let d16 = w16.iter().zip(&r["wave16"]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("sinc wave16: {} against {}, max diff {d16:.8}", w16.len(), r["wave16"].len());
    assert_eq!(w16.len(), r["wave16"].len(), "sinc resampler length");
    assert!(d16 < 1e-4, "sinc resampler diff {d16}");
    let ids_sinc = encode_wav(&gpu, &blas, &w, &r["wave"], &w16).unwrap();
    eprintln!("sinc resampler ids: {}/{} ({:.2}%)", share(&ids_sinc), ids.len(), 100.0 * share(&ids_sinc) as f32 / ids.len() as f32);
    assert!(share(&ids_sinc) * 1000 >= ids.len() * 995, "encode_wav: the sinc resampler gives only {}/{}", share(&ids_sinc), ids.len());

    // The F32 DAC acoustic path removes the code flips, so both halves keep 99.87%. The two
    // remaining flips are near ties in the RVQ distance.
    assert!(same * 1000 >= ids.len() * 995, "encode_wav: only {same}/{} match", ids.len());
}

#[test]
#[ignore = "needs the GPU, the audio tokenizer, the prompt WAV and the encoder fixture"]
fn prepare_and_encode_from_the_wav() {
    use jeuvoice_core::audio;
    use jeuvoice_omnivoice::audio_encode::encode_wav;
    use jeuvoice_omnivoice::audio_prep::prepare_wave;
    let (gpu, blas, w) = weights();
    let r = fixture();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/reference/omnivoice/prompt8.wav");
    let clip = audio::decode(&path).unwrap();
    let started = std::time::Instant::now();
    let w24 = audio::resample_sinc(&clip, 24_000);
    let prep = prepare_wave(&w24.samples, 24_000);
    eprintln!("prepare: {} samples in {:.2} s", prep.len(), started.elapsed().as_secs_f64());

    let want = &r["wave"];
    assert_eq!(prep.len(), want.len(), "prepared length");
    let max = prep.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let exact = prep.iter().zip(want).filter(|(a, b)| a == b).count();
    eprintln!("prepare max {max:.8}, exact {exact}/{}", prep.len());
    // The engine and the port quantize to 16 bits, so a sample can land one step apart.
    assert!(max <= 2.0 / 32768.0, "prepare max {max}");

    let w16 = audio::resample_sinc(&audio::Audio { samples: prep.clone(), rate: 24_000 }, 16_000).samples;
    let ids = encode_wav(&gpu, &blas, &w, &prep, &w16).unwrap();
    let codes = &r["codes"];
    let share = ids.iter().zip(codes).filter(|(a, b)| **a == **b as i32).count();
    eprintln!("from the WAV: {share}/{} ids equal ({:.2}%)", ids.len(), 100.0 * share as f32 / ids.len() as f32);
    assert!(share * 1000 >= ids.len() * 995, "from the WAV: only {share}/{} match", ids.len());

    // The prompt file the app hands to the engine.
    use jeuvoice_omnivoice::audio_prep;
    use jeuvoice_omnivoice::prompt_file::ClonePrompt;
    let prompt = ClonePrompt::new(ids, audio_prep::rms(&w24.samples), "referans metin".into()).unwrap();
    let dir = std::env::temp_dir().join("jeuvoice-prompt-test");
    let path = dir.join("ref.bin");
    prompt.write(&path).unwrap();
    let back = ClonePrompt::read(&path).unwrap();
    std::fs::remove_file(&path).ok();
    assert_eq!(back, prompt);
    eprintln!("prompt file: {} frames, rms {:.4}", back.frames(), back.rms);
}

#[test]
#[ignore = "needs the GPU, the audio tokenizer, the 5 s prompt WAV and its fixture"]
fn a_short_clip_matches_the_engine() {
    use jeuvoice_core::audio;
    use jeuvoice_omnivoice::audio_encode::encode_wav;
    use jeuvoice_omnivoice::audio_prep::prepare_wave;
    let (gpu, blas, w) = weights();
    let r = reference(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/reference/omnivoice/audio/s5.encoder.f32.safetensors")
            .to_str()
            .unwrap(),
    );
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/reference/omnivoice/prompt5.wav");
    let clip = audio::decode(&path).unwrap();
    let w24 = audio::resample_sinc(&clip, 24_000);
    let prep = prepare_wave(&w24.samples, 24_000);
    assert_eq!(prep.len(), r["wave"].len(), "prepared length");

    let w16 = audio::resample_sinc(&audio::Audio { samples: prep.clone(), rate: 24_000 }, 16_000).samples;
    let started = std::time::Instant::now();
    let ids = encode_wav(&gpu, &blas, &w, &prep, &w16).unwrap();
    let codes = &r["codes"];
    assert_eq!(ids.len(), codes.len(), "id count");
    let same = ids.iter().zip(codes).filter(|(a, b)| **a == **b as i32).count();

    // The stages too, so a length change cannot hide behind the id count.
    use jeuvoice_omnivoice::audio_encode::{acoustic_encoder, encoder_semantic, hubert_encoder_with_taps, hubert_features};
    let hf = hubert_features(&gpu, &blas, &w, &w16).unwrap();
    let hub = hubert_encoder_with_taps(&gpu, &blas, &w, &hf, &mut |_, _, _| {}).unwrap();
    let se = encoder_semantic(&gpu, &blas, &w, &hub.semantic).unwrap();
    let ac = acoustic_encoder(&gpu, &blas, &w, &prep).unwrap();
    let max_of = |got: &[half::f16], want: &[f32]| {
        let max = got.iter().zip(want).map(|(a, b)| (a.to_f32() - b).abs()).fold(0.0f32, f32::max);
        (max, want.iter().map(|v| v.abs()).fold(0.0f32, f32::max))
    };
    let (fm, fp) = max_of(&hf, &r["hubert_input"]);
    let (sm, sp) = max_of(&se, &r["encoder_semantic"]);
    let ac16: Vec<half::f16> = ac.iter().map(|&v| half::f16::from_f32(v)).collect();
    let (am, ap) = max_of(&ac16, &r["acoustic_encoder"]);
    eprintln!("short stages: hubert {fm:.6}/{fp:.2}, semantic {sm:.6}/{sp:.2}, acoustic {am:.6}/{ap:.2}");
    eprintln!(
        "short clip: {} frames in {:.2} s, {same}/{} ids equal ({:.2}%)",
        ids.len() / 8,
        started.elapsed().as_secs_f64(),
        ids.len(),
        100.0 * same as f32 / ids.len() as f32
    );
    // Six ids sit on a near tie at this length, so the bound is 99%.
    assert!(same * 1000 >= ids.len() * 990, "short clip: only {same}/{} match", ids.len());
}

#[test]
#[ignore = "needs the GPU, the audio tokenizer and the encoder fixture"]
fn fc_and_rvq_match_the_reference() {
    use jeuvoice_omnivoice::audio_encode::{fc, rvq_encode};
    let (gpu, blas, w) = weights();
    let r = fixture();
    let acoustic: Vec<half::f16> = r["acoustic_encoder"].iter().map(|&v| half::f16::from_f32(v)).collect();
    let semantic: Vec<half::f16> = r["encoder_semantic"].iter().map(|&v| half::f16::from_f32(v)).collect();
    let emb = fc(&gpu, &blas, &w, &acoustic, &semantic).unwrap();
    let want_fc = &r["fc"];
    let t = 186usize;
    let max = (0..1024)
        .flat_map(|c| (0..t).map(move |p| (c, p)))
        .map(|(c, p)| (emb[c * t + p].to_f32() - want_fc[p * 1024 + c]).abs())
        .fold(0.0f32, f32::max);
    let peak = want_fc.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    eprintln!("fc max {max:.6} against peak {peak:.6}");
    assert!(max < 0.01 * peak, "fc max {max} against peak {peak}");

    let ids = rvq_encode(&gpu, &blas, &w, &emb).unwrap();
    let want = &r["codes"];
    let same = ids.iter().zip(want).filter(|(a, b)| **a == **b as i32).count();
    eprintln!("rvq codes: {same}/{} equal ({:.2}%)", ids.len(), 100.0 * same as f32 / ids.len() as f32);
    // A near tie can flip one code under F16. Require at least 99.5%.
    assert!(same * 1000 >= ids.len() * 995, "rvq codes: only {same}/{} equal", ids.len());
}

#[test]
#[ignore = "needs the GPU, the audio tokenizer and the encoder fixture"]
fn acoustic_encoder_matches_the_reference() {
    use jeuvoice_omnivoice::audio_encode::acoustic_encoder;
    let (gpu, blas, w) = weights();
    let r = fixture();
    let started = std::time::Instant::now();
    let y = acoustic_encoder(&gpu, &blas, &w, &r["wave"]).unwrap();
    eprintln!("acoustic: {} values in {:.2} s", y.len(), started.elapsed().as_secs_f64());
    let want = &r["acoustic_encoder"];
    let t = y.len() / 256;
    let max = (0..256)
        .flat_map(|c| (0..t).map(move |p| (c, p)))
        .map(|(c, p)| (y[c * t + p] - want[c * t + p]).abs())
        .fold(0.0f32, f32::max);
    let peak = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    eprintln!("acoustic max {max:.6} against peak {peak:.6}");
    // F32 through the whole DAC encoder. The engine fp16 path is NaN, so the bound comes from
    // the reference itself: 0.1% of the peak.
    assert!(max < 0.001 * peak, "acoustic max {max} against peak {peak}");
}

#[test]
#[ignore = "needs the GPU, the audio tokenizer and the encoder fixture"]
fn hubert_matches_the_reference() {
    let (gpu, blas, w) = weights();
    let r = fixture();
    let input: Vec<half::f16> = r["hubert_input"].iter().map(|&v| half::f16::from_f32(v)).collect();
    let mut got: HashMap<String, Vec<f32>> = HashMap::new();
    let started = std::time::Instant::now();
    let last = hubert_encoder_with_taps(&gpu, &blas, &w, &input, &mut |name: &str, ar: &Arena, t: &Tensor| {
        let v = ar.download::<half::f16>(&gpu, t).unwrap();
        got.insert(name.to_string(), v.into_iter().map(|x| x.to_f32()).collect());
    })
    .unwrap();
    eprintln!("hubert: {} values in {:.2} s, {} taps", last.hidden.len(), started.elapsed().as_secs_f64(), got.len());

    // Check the stages in order, so the first wrong one names itself.
    for key in [
        "hubert_initial_norm",
        "hubert_l0_attention",
        "hubert_l0_inter",
        "hubert_l0_out",
        "hubert_layer_00",
        "hubert_layer_11",
    ] {
        let ours = &got[key];
        let want = &r[key];
        let max = ours.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let mean: f32 = ours.iter().zip(want).map(|(a, b)| (a - b).abs()).sum::<f32>() / ours.len() as f32;
        let peak = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let outside = ours.iter().zip(want).filter(|(a, b)| (*a - *b).abs() > 0.05 * peak).count();
        eprintln!("{key}: max {max:.6}, mean {mean:.6}, peak {peak:.6}, outside 5% {outside}/{}", ours.len());
        assert!(max < 0.02 * peak, "{key}: max {max} against peak {peak}");
    }
}

/// A release must leave the card free for the main model. The test encodes a clip, releases,
/// and encodes again: the second call loads the model again and gives the same ids, so the
/// release frees the memory without breaking the encoder.
#[test]
#[ignore = "needs the GPU, the audio tokenizer and the prompt WAV"]
fn a_release_frees_the_card_and_the_encoder_still_works() {
    use jeuvoice_core::audio;
    use jeuvoice_omnivoice::audio_encode::{encode_reference, release_encoder};
    use jeuvoice_omnivoice::audio_prep::prepare_wave;

    let gpu = Gpu::open(0).unwrap();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/reference/omnivoice/prompt8.wav");
    let clip = audio::decode(&path).unwrap();
    let w24 = audio::resample_sinc(&clip, 24_000);
    let prep = prepare_wave(&w24.samples, 24_000);
    let w16 = audio::resample_sinc(&audio::Audio { samples: prep.clone(), rate: 24_000 }, 16_000).samples;

    let free_before = gpu.free_vram().unwrap();
    let started = std::time::Instant::now();
    let first = encode_reference(&prep, &w16).unwrap();
    let first_secs = started.elapsed().as_secs_f64();
    let held = gpu.free_vram().unwrap();
    eprintln!(
        "the encode takes {first_secs:.2} s, {} frames, the card loses {} MB",
        first.len() / 8,
        (free_before - held) >> 20
    );
    assert!(held < free_before, "the encoder did not take video memory");

    let started = std::time::Instant::now();
    release_encoder().expect("the release frees the card");
    let release_secs = started.elapsed().as_secs_f64();
    // The driver can return the memory a moment after the free, so watch the card for a while.
    let mut freed = gpu.free_vram().unwrap();
    for _ in 0..25 {
        if freed + (128 << 20) >= free_before {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
        let seen = gpu.free_vram().unwrap();
        eprintln!("free {} MB after the release", seen >> 20);
        freed = seen;
    }
    eprintln!(
        "the release waits {release_secs:.2} s and gives back {} MB",
        (freed - held) >> 20
    );
    // The allocation rounds to the driver granularity, so a few MB may stay with the context.
    assert!(
        freed + (128 << 20) >= free_before,
        "the card is still short: {} MB before, {} MB after",
        free_before >> 20,
        freed >> 20
    );

    // The encode API still works after the release: it loads the model again.
    let started = std::time::Instant::now();
    let second = encode_reference(&prep, &w16).unwrap();
    eprintln!("the second encode takes {:.2} s after the release", started.elapsed().as_secs_f64());
    assert_eq!(second, first, "the same clip gives the same ids");
    release_encoder().expect("the second release frees the card");
}