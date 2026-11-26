# Ders 15: HuBERT özellik çıkarıcı (position conv, GroupNorm ve GELU)

Bu ders Faz 4'ün ilk iki kernel'ini anlatır: gruplu position convolution ve kanal başına GroupNorm artı GELU. HuBERT bu ikisini ham dalga formunun üstünde çalıştırır, sonra 12 transformer katmanı gelir.

Ölçümler: RTX 3050 Ti Laptop, 20 SM, bellek sınırı 192 GB/s, fp16 tensor zirvesi 15,2 TF/s. `target\release\gpu-bench.exe posconv_depthwise_f16` ve `... groupnorm_gelu_f16`.

## 1. Ne yapıyor?

**Position convolution.** 768 kanallı `x` üzerinde, 16 gruplu bir `Conv1d`: kernel 128, padding 64, son örnek atılır. Bir çıktı kanalı, kendi grubundaki 48 giriş kanalını 128 kernel boyunca toplar:

`out[c, t] = sum_{wi=0..47} sum_{k=0..127} x[group·48 + wi, t + k - 64] · w[c, wi, k] + b[c]`

Sonra `gelu(out)` uygulanır. Grup `c / 48`'dir.

**GroupNorm ve GELU.** İlk conv katmanının çıktısında 512 grup vardır, her grup tek kanaldır. Yani her kanal kendi zaman ekseninde normalize edilir:

`y = (x - mean_t(x)) / sqrt(var_t(x) + 1e-5) · gamma + beta`, sonra `gelu(y)`.

## 2. Neden gerekli, ne sıklıkla çalışır?

HuBERT, 16 kHz dalga formunu 20 ms'lik çerçevelere indirir. İlk yedi conv katmanı 119360 örneği 372 çerçeveye indirir. Position convolution her çerçeveye konum bilgisi ekler. GroupNorm ilk conv katmanının çıktısını dengeler. Bu iki adım her ses klonlama isteğinde bir kez çalışır; transformer katmanları gibi 12 kez değil.

## 3. Naive hâl ve ölçümü

Position convolution ilk sürümde thread başına bir çıktı hesaplıyordu. Her thread 48 × 128 = 6144 çarpım yapıyor ve bu değerleri global bellekten okuyor. Paylaşılan bellek yok.

```
posconv_depthwise_f16   768x372 k128   11969.9 us   0.3 TF/s   %2
```

Grup başına 1,75 milyar çarpım var. 12 ms'de bu 0,15 TF/s eder. Kernel tensor çekirdeği kullanmıyor, saf skaler FMA. Darboğaz hesap, bellek değil.

GroupNorm ilk sürümde bloğun tamamı için yerel bir `[f32; 512]` dizisi kullanıyordu. Bu dizi register'a sığmaz ve local memory'ye düşer. İki warp indirgemesiyle değiştirildi:

```
groupnorm_gelu_f16   512x23871   497.6 us   98.2 GB/s   %51
```

## 4. Hızlandırma adımları

### 4.1 GroupNorm'da yerel diziyi kaldır (local memory → warp indirgesi)

Yerel `[f32; 512]` dizisi her thread için 2 KB demekti. İki değer (toplam ve kareler toplamı) `warp::reduce_sum_f32` ile indirgenir, sekiz warp sonucu küçük bir `SharedArray`'de birleşir. Böylece `ld.local` sıfır olur. Ölçüm 497,6 µs, bellek sınırının %51'i.

### 4.2 GELU'yu erf formuna çevir

HuBERT `nn.GELU` kullanır, yani tam erf formu. İlk sürüm tanh yaklaşımını kullanıyordu. Fark değer başına yaklaşık 1e-3'tür. Tek başına küçük görünür, ama 12 katman boyunca birikir. Kernel artık cihaz `gelu(v)` fonksiyonunu çağırıyor. CPU referansı `libm::erf` kullanıyor. Ölçüm değişmedi (bellek sınırlı), ama doğruluk düzeldi: position-conv hatası tepe değerinin %3,6'sından %0,035'ine indi. Bu düşüşün çoğu eksik bias'tan geldi; GELU formu kalan küçük payı düzeltti.

### 4.3 Bias'ı GELU'dan önce ekle

`nn.Conv1d` bias'lıdır ve checkpoint bias'ı saklar. İlk sürüm bias'ı eklemiyordu. Bias GELU'dan **önce** eklenir: `gelu(conv(x) + b)`. Bu tek eksik, position-conv hatasını 0,41'den 0,004'e indirdi. En büyük kazanç doğrulukta oldu, hızda değil.

## 5. Kartın sınırı ve ne kadar yaklaştık

Position convolution hâlâ %2'de. Sebep net: thread başına 6144 okuma, paylaşılan bellek yok. Bir sonraki adım K dilimini paylaşılan belleğe almak ya da im2col artı GEMM yolunu kullanmak olabilir. 1,75 milyar çarpım tensor çekirdeğinde 15,2 TF/s ile yaklaşık 0,23 ms sürer; bugünkü 12 ms'nin çok altında. Yani burada büyük bir pay var.

GroupNorm %51'de. Her kanal tek blok, 23871 örneği 256 thread ile iki geçişte okuyor. Bellek yolu ve `erf` birlikte sınırlıyor.

## 6. PTX ve Nsight'ta neye bakmalı

PTX (`target\oxide-ptx\jeuvoice_gpu.ptx`):

- `posconv_depthwise_f16` içinde `ld.local` ve `st.local` sıfır olmalı.
- `groupnorm_gelu_f16` içinde `ld.local` sıfır olmalı. Varsa yerel dizi geri gelmiş demektir.
- Her iki kernel'de GELU için `erf.approx` veya `tanh` yerine erf çağrısı görünmeli. `tanh` görünüyorsa yaklaşım geri gelmiş demektir.

Nsight Compute:

```powershell
ncu --set full -k regex:posconv_depthwise -c 2 target\release\gpu-bench.exe posconv_depthwise_f16
ncu --set full -k regex:groupnorm_gelu -c 2 target\release\gpu-bench.exe groupnorm_gelu_f16
```

- **Compute (SM) Throughput**: position conv'da yüksek, bellek düşük. Darboğaz hesap.
- **Memory Throughput**: GroupNorm'da %51 civarı.
- **Achieved Occupancy**: position conv'da register ve blok sayısına bak.

## 7. Alıştırmalar

1. **K'yı paylaşılan belleğe al.** Position conv'da 48 × 128 ağırlığı blok başına bir kez yükle. 12 ms'den ne kadar iner?
2. **im2col artı GEMM.** 16 grubu ayrı GEMM'lere böl. Tensor çekirdeğiyle ölç.
3. **GroupNorm'da tek geçiş.** İlk geçişte değerleri shared memory'de tut. 23871 örnek 48 KB'a sığmaz; dilimleyerek dene.
4. **GELU'yu erfe yaklaş.** `erf.approx` var mı? Doğruluk ve hızı ölç.
5. **Bias'ı birleştir.** Bias'ı ağırlık katlamasıyla conv'a göm. Bir okuma eksilir mi?
