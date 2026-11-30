# Ders 16: ELU, tam GELU ve en yakın kod

Bu ders Faz 4'ün üç küçük ama kritik kernel'ini anlatır: ELU, tam GELU ve RVQ için en yakın kod araması. Üçü de tek tek basit; asıl konu, ses kodeçinde küçük bir yuvarlamanın kod seçimini değiştirmesi.

Ölçümler: RTX 3050 Ti Laptop, 20 SM. `target\release\gpu-bench.exe` ve `tests/audio_ops.rs`.

## 1. Ne yapıyor?

**ELU:** `y = x` eğer `x > 0`, değilse `y = exp(x) - 1`. Semantic encoder'ın her rezidü ünitesi iki kez kullanır.

**Tam GELU:** `y = 0.5 · x · (1 + erf(x / √2))`. HuBERT'ın feature conv'ları, FFN'i ve position conv'u bu formu kullanır.

**En yakın kod:** Her çerçeve için 1024 kod arasından Öklid olarak en yakını seçilir:

`id = argmax_c (2·h·E_c - ||E_c||²)`

`h` 64 boyutlu vektör, `E_c` kod vektörü. Eşitlikte en küçük indeks kazanır, çünkü PyTorch `argmax` böyle davranır.

## 2. Neden gerekli, ne sıklıkla çalışır?

ELU ve GELU semantic ve acoustic encoder'da onlarca kez çalışır. En yakın kod sekiz kez çalışır, her quantizer için bir kez, 186 çerçeve üzerinde. Ses klonlama isteğinde bir kez.

En yakın kod, tüm encoder'ın çıktısını belirler. Önceki katmanlarda küçük bir hata, iki kodun mesafesini ters çevirebilir. Bu yüzden bu kernel'in eşik kuralı ve sırası önemlidir.

## 3. Naive hâl ve ölçümü

Üç kernel de önce basit yazıldı. ELU ve GELU tek thread, tek değer; bellek sınırında. En yakın kod thread başına bir çerçeve, 1024 kod × 64 boyut taraması.

ELU ve GELU bellek sınırlı olduğu için hız adımı gerekmedi. En yakın kod hesap sınırlı: çerçeve başına 65536 çarpım. 186 çerçeve için 12,2 milyon çarpım, tek seferde ihmal edilebilir.

## 4. Hızlandırma adımları

### 4.1 GELU'yu tam erfe çevir

İlk sürümler tanh yaklaşımını kullanıyordu. HuBERT `nn.GELU` kullanır, yani erf formu. Fark değer başına yaklaşık 1e-3. Tek başına küçük, ama position conv hatası 0,41'den 0,004'e inen düzeltmenin bir parçası oldu. Kernel artık ortak cihaz `gelu(v)` fonksiyonunu çağırıyor.

### 4.2 En yakın kodda normu önceden hesapla

Naive sürüm her kod için `||E||²` toplamını yeniden hesaplıyordu. Bu, çerçeve başına 1024 × 64 ekstra çarpım demek. Normlar bir kez host'ta hesaplanıp F32 tensör olarak geçirildi. Kernel yalnızca nokta çarpımı ve bir çıkarma yapar.

### 4.3 Eşitlikte en küçük indeks

`argmax` PyTorch'ta eşitlikte ilk indeksi döndürür. Kernel `>` ile karşılaştırır, `>=` ile değil. Böylece eşit skorda küçük indeks kalır. Bu kural olmadan iki kod rastgele yer değiştirir ve test kararsız olur.

### 4.4 DAC yolu F32'ye geçince üç ikiz kernel

Acoustic encoder F16'da kodların %89'unu tutuyordu. Korelasyon 0,99987 olduğu için hata mantıkta değil, yuvarlamadaydı. Çıkış F32'ye alındı ve `conv1d_im2col_gen_f32`, `snake_f32`, `bias_add_rows_f32` eklendi. Aynı algoritma, aynı indeks düzeni; yalnızca eleman tipi `f32`.

Snake önce host'ta f64 `sin` ile yazıldı. Doğru sonuç verdi ama tek başına 2,4 s sürdü: ilk blokta 64 × 178560 değer, blok başına yedi Snake. GPU'ya taşındı ve `sin_approx_f32` kullanıldı. Hata 0,000064'ten 0,000095'e çıktı, süre 2,93 s'den 1,32 s'ye indi. Kodlar aynı kaldı: 1486/1488.

## 5. Kartın sınırı ve ne kadar yaklaştık

ELU ve GELU bellek sınırında; iki okuma-yazma, az hesap. En yakın kod 12 milyon çarpım, tek çalıştırmada mikrosaniyeler. Üçü de encoder'ın toplam süresinde küçük.

`snake_f32` 64 × 178560 elemanda 505,6 µs, `bias_add_rows_f32` 506,3 µs; ikisi de bellek sınırının %94'ünde. `conv1d_im2col_gen_f32` 40,0 µs, %74. F32 yolun kalan süresi kernel'lerde değil, operasyonlar arası PCIe trafiğinde: her op girdisini yükleyip çıktısını indiriyor.

Asıl sınır encoder'ın başka yerinde: position convolution 12 ms. Bu dersin kernel'leri darboğaz değil.

## 6. PTX ve Nsight'ta neye bakmalı

- `elu_f16` ve `gelu_f16` içinde `ld.local` sıfır olmalı.
- `gelu_f16` içinde `erf` çağrısı görünmeli; `tanh` görünürse yaklaşım geri gelmiş demektir.
- `nearest_code_f16` içinde `div` olmamalı; döngü sabit sınırlı.
- Nsight'ta bu üç kernel'i ayrı ayrı ölçmek yerine encoder'ın toplamına bak.

## 7. Alıştırmalar

1. **ELU'yu F16'da yaklaşık hesapla.** `exp` yerine `exp2.approx` kullan. Doğruluk ve hızı ölç.
2. **En yakın kodu blok başına birden çok çerçeveyle yaz.** 186 çerçeve az; blok doluluğu düşük olabilir.
3. **Kod tablosunu paylaşılan belleğe al.** 1024 × 64 f16 = 128 KB, sığmaz. Dilimleyerek dene.
4. **Eşitlik kuralını boz.** `>=` yap ve testin hangi kodlarda kaydığını gör.
5. **F32 karşılaştır.** En yakın kodu F32 özelliklerle çalıştır. Kod eşleşmesi artıyor mu? Ölç.
