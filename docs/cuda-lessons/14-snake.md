# Ders 14: Snake aktivasyonu (Higgs ses kodeçi)

Bu derste DAC çözücünün Snake katmanını yazıyoruz. Faz 3, ses token'larını 24 kHz dalgaya çevirir. Her rezidü ünitesi ve her yükseltme bloğu Snake kullanır.

Ölçümler: RTX 3050 Ti Laptop, 20 SM, bellek sınırı 192 GB/s. `target\release\gpu-bench.exe snake_f16`. Ölçüm şekli `[32, 205440]`: kanal sayısı 32, örnek sayısı 205440 (214 kare × 960).

## 1. Ne yapıyor?

Formül (PyTorch `Snake1d.forward`, `modeling_dac.py:95-100`):

`y = x + (alpha + 1e-9)⁻¹ · sin(alpha · x)²`

`x` F16, `alpha` kanal başına bir F32 değer. Üretimde `alpha` `[1, C, 1]` şeklindedir. Biz onu `[C]` olarak okuruz. Çıktı yine F16'dır.

Katman doğrusal değildir. Sinyale periyodik bir kıvrım ekler. Kare dalga yerine yumuşak ama tekrar eden bir eğri üretir. Bu, ses kodeçinin yüksek frekansları geri kurmasını sağlar.

## 2. Neden gerekli, ne sıklıkla çalışır?

Beş yükseltme bloğunun her birinde bir Snake vardır. Ayrıca 15 rezidü ünitesinin her birinde iki Snake (snake1 ve snake2) vardır. Çözücünün sonunda bir Snake daha var. Toplam: `5 + 15·2 + 1 = 36` Snake çağrısı, bir render'daki her adım için.

En büyük çağrı son bloğun önündedir: 32 kanal × 205440 örnek = 6,57 milyon değer. Benim ölçüm şeklim bu en büyük çağrıyı kullanır.

## 3. Naive hâl ve ölçümü

İlk sürüm üç şey yapıyordu:

1. `libm::sinf` ile gerçek sinüs.
2. Kanal indeksini `usize` bölmesiyle bulma: `i / cols`.
3. Tüm işi F32'de yapıp sonda F16'ya yuvarlama.

```
snake_f16   32x205440   252.2 µs   104.3 GB/s   %54
```

PTX'te `sin.f32` ve `div.u64` vardı. İkisi de pahalı. Bellek sınırının yarısına bile erişilmedi.

## 4. Hızlandırma adımları

### 4.1 Yaklaşık sinüs (252,2 → 219,5 µs)

`libm::sinf` yerine `cuda_device::float::sin_approx_f32` kullandık. PTX'te tek komut: `sin.approx.f32`. Kartın sinüs birimi var. Doğruluk testi 1e-3 göreli sınırın altında kaldı.

```
snake_f16   32x205440   219.5 µs   119.8 GB/s   %62
```

Kazanç %13. Sinüs artık darboğaz değil.

### 4.2 32 bit bölme (219,5 → 195,4 µs)

`n` ve `cols` parametrelerini `usize` yerine `u32` yaptık. `div.u64`, `div.u32` oldu. 64 bit bölme donanımda yok, derleyici uzun bir dizi komut üretiyordu.

```
snake_f16   32x205440   195.4 µs   134.6 GB/s   %70
```

Kazanç %11. Test aynı kaldı, çünkü indeksler zaten 32 bit sınırında.

### 4.3 Sihirli bölme (195,4 → 176,1 µs)

Bölmeyi tamamen kaldırdık. Host, `cols` ve en büyük indeks için çarpma-kaydırma çiftini bir kez hesaplar. `FastDiv` bu çifti doğrular ve önbelleğe alır. Kernel'de `fast_div(i, magic, shift)` tek `mul.wide.u32` + `shr.u64` olur.

```
snake_f16   32x205440   176.1 µs   149.3 GB/s   %78
```

Kazanç %10. Toplam hızlanma 252,2 → 176,1 µs, yani %30.

Bir tuzak: ilk denemede `FastDiv::new` her çağrıda yeniden kuruldu. Büyük bölen için doğrulama 6,5 milyon adım sürdü. Event zamanı 31 ms'e çıktı. Sebep GPU değil, host'tu. `fast_div` önbellekli sürümü bunu çözer. Önbellek olmadan ölçüm yanlış olur.

## 5. Kartın sınırı ve ne kadar yaklaştık

6,57 milyon değer. Her değer için 2 bayt okuma ve 2 bayt yazma: 26,3 MB. 176,1 µs'de 149,3 GB/s. Kartın 192 GB/s sınırının %78'i.

Kalan boşluk iki kaynaktan geliyor. Biri `div.rn.f32`: bölme formülde hâlâ var. Diğeri F16 dönüşümleri ve yuvarlama. İkisi de az sayıda komut. Doluluk sınırı değil, bellek yolu ve hesap birlikte belirliyor.

## 6. PTX ve Nsight'ta neye bakmalı

PTX (`target\oxide-ptx\jeuvoice_gpu.ptx`), `snake_f16` gövdesi:

- `sin.approx.f32` olmalı. `sin.f32` varsa 4.1 geri alınmış demektir.
- `div.u32` veya `div.u64` olmamalı. Varsa 4.2 veya 4.3 eksik.
- `mul.wide.u32` ve `shr.u64` birlikte görünmeli. Bunlar sihirli bölmeden gelir.
- `ld.local` ve `st.local` sıfır olmalı. Dizi yok, sadece skaler değerler var.

Nsight Compute:

```powershell
ncu --set full -k regex:snake_f16 -c 2 target\release\gpu-bench.exe snake_f16
```

- **Memory Throughput**: 149 GB/s civarında olmalı.
- **SM Throughput**: sinüs birimi ve F32 bölme karışık görünür.
- **Achieved Occupancy**: düşük değil, kernel basit.

## 7. Alıştırmalar

1. **Bölmeyi kaldır.** `div.rn.f32` yerine `rcp_approx_ftz_f32` kullan. `y = x + p·p·rcp(alpha + 1e-9)`. Ölç ve doğruluğu kontrol et.
2. **2 boyutlu grid.** Thread başına bir örnek yerine blok başına bir kanal ver. Bölme hiç gerekmez. 176 µs'yi geçebilir misin?
3. **F16 alpha.** Alpha'yı F16 tut, F32'ye genişletmenin maliyetini ölç. Ses kalitesi değişiyor mu?
4. **Küçük şekil.** `[1024, 214]` için ölç. Bellek sınırına yaklaşır mı, yoksa launch yükü mü baskın?
5. **Sinüsün sınırı.** `alpha·x` değerini 20'ye çıkar. `sin.approx.f32` doğruluğu bozuluyor mu? Referansla karşılaştır.
