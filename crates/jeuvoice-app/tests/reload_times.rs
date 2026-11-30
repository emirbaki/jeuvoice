//! How long each model family takes to load again on this machine (Phase 5, WP-1, step 3).
//!
//! The card owner unloads a family before another one loads, so a switch between
//! transcription and a render costs one reload. These are the numbers the plan needs.
//!
//!   scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels --release --test reload_times -- --ignored --nocapture --test-threads 1
//!
//! One family at a time: each model is dropped before the next one loads, so a 4 GB card is
//! enough. The numbers go into `docs/development-log.md`.

use std::time::Instant;

/// Load a model twice and report the second load: the first pays the warm-up of the driver.
fn twice(what: &str, mut load: impl FnMut() -> String) {
    let started = Instant::now();
    let first = load();
    let first_secs = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let second = load();
    let second_secs = started.elapsed().as_secs_f64();
    eprintln!("{what}: reload {second_secs:.2} s (first {first_secs:.2} s), {first} then {second}");
}

#[test]
#[ignore = "needs the GPU, the Whisper model, the main model and the encoder weights"]
fn the_reload_time_of_each_model_family() {
    let whisper_model = jeuvoice_whisper::model_path();
    assert!(whisper_model.is_file(), "{} is missing", whisper_model.display());

    // 1. Whisper through whisper.cpp. The CUDA build is gone, so this loads on the CPU now.
    twice("whisper.cpp (CPU)", || {
        let m = jeuvoice_whisper::WhisperRs::load(&whisper_model, true).expect("whisper.cpp loads");
        let on_gpu = m.on_gpu;
        drop(m);
        format!("on_gpu {on_gpu}")
    });

    // 2. Whisper through the Rust kernels, the path Phase 1 added.
    #[cfg(feature = "cuda-kernels")]
    twice("rust whisper (GPU)", || {
        let m = jeuvoice_whisper::cuda::transcriber::CudaWhisper::load(&whisper_model).expect("the Rust Whisper loads");
        drop(m);
        "loaded".to_string()
    });

    // 3. The voice model with the adapter the app uses.
    #[cfg(feature = "cuda-kernels")]
    {
        use jeuvoice_omnivoice::config::{default_cache_root, model_dir};
        use jeuvoice_omnivoice::paths::{adapter_dir, data_models_dir};
        use jeuvoice_omnivoice::service::Voice;

        let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref())
            .expect("the main model folder");
        let models = data_models_dir(None, std::env::var("APPDATA").ok().as_deref()).expect("the app data folder");
        let adapter = adapter_dir(&models);
        eprintln!("the voice adapter: {adapter:?}");
        twice("the voice (main model + adapter)", || {
            let v = Voice::load(&dir, adapter.as_deref()).expect("the voice loads");
            drop(v);
            format!("adapter {}", adapter.is_some())
        });

        // 4. The clone encoder. The model load hides in the first encode, so the numbers are
        //    the whole call: cold (load + encode), warm (encode), and after a release (load +
        //    encode again). The reload is the third number minus the warm one.
        use jeuvoice_core::audio;
        use jeuvoice_omnivoice::audio_encode::{encode_reference, release_encoder};
        use jeuvoice_omnivoice::audio_prep::prepare_wave;

        let clip = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/reference/omnivoice/prompt8.wav");
        let decoded = audio::decode(&clip).expect("the prompt clip");
        let w24 = audio::resample_sinc(&decoded, 24_000);
        let prep = prepare_wave(&w24.samples, 24_000);
        let w16 = audio::resample_sinc(&audio::Audio { samples: prep.clone(), rate: 24_000 }, 16_000).samples;
        let started = Instant::now();
        let first = encode_reference(&prep, &w16).expect("the encoder runs");
        let cold = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let warm_ids = encode_reference(&prep, &w16).expect("the encoder runs again");
        let warm = started.elapsed().as_secs_f64();
        release_encoder().expect("the release waits");
        let started = Instant::now();
        let after = encode_reference(&prep, &w16).expect("the encoder loads again");
        let reloaded = started.elapsed().as_secs_f64();
        assert_eq!(first, warm_ids);
        assert_eq!(first, after);
        eprintln!(
            "the clone encoder: cold {cold:.2} s, warm {warm:.2} s, after a release {reloaded:.2} s, so the reload is {:.2} s",
            reloaded - warm
        );
        release_encoder().expect("the last release waits");
    }
}
