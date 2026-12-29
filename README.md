# Pengenalan Aktivitas Manusia Berbasis Smartphone Menggunakan XGBoost dan Interpretasi SHAP

Proyek ini menerapkan *machine learning* untuk mengenali aktivitas manusia (*Human Activity Recognition* atau HAR) berdasarkan data sensor smartphone. Model XGBoost digunakan untuk mengklasifikasikan enam aktivitas. Evaluasi dirancang secara *subject-independent* agar model diuji pada subjek yang tidak muncul dalam data pelatihan. SHAP digunakan untuk membantu menjelaskan kontribusi fitur terhadap prediksi model.

## Gambaran Proyek

Eksperimen menggunakan pembagian data resmi dari dataset **UCI Human Activity Recognition Using Smartphones**.

| Komponen | Keterangan |
|---|---|
| Data pelatihan | 7.352 observasi dari 21 subjek |
| Data pengujian | 2.947 observasi dari 9 subjek yang tidak muncul pada data pelatihan |
| Fitur masukan | 561 fitur hasil ekstraksi domain waktu dan frekuensi |
| Kelas target | 6 aktivitas |
| Model | XGBoost |
| Validasi | 5-fold GroupKFold berdasarkan subjek |
| Optimasi hiperparameter | RandomizedSearchCV dengan 20 konfigurasi |
| Interpretabilitas | Feature importance XGBoost dan SHAP TreeExplainer |

Desain *subject-independent* memastikan bahwa data dari subjek yang sama tidak muncul sekaligus pada data pelatihan dan pengujian. Dengan demikian, evaluasi mengukur kemampuan model dalam mengenali aktivitas dari individu yang belum pernah dilihat selama pelatihan.

## Dataset

Proyek ini menggunakan **UCI Human Activity Recognition Using Smartphones**.

Tautan dataset: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

Dataset tidak disertakan dalam repository ini. Unduh file ZIP dari halaman UCI, lalu letakkan pada lokasi berikut:

```text
data/UCI HAR Dataset.zip
```

Notebook akan mengekstrak arsip secara otomatis. Jika nama atau lokasi file berbeda, sesuaikan variabel `ZIP_PATH` pada bagian konfigurasi notebook.

## Aktivitas yang Diklasifikasikan

Model memprediksi enam aktivitas berikut:

1. Walking, berjalan.
2. Walking Upstairs, berjalan menaiki tangga.
3. Walking Downstairs, berjalan menuruni tangga.
4. Sitting, duduk.
5. Standing, berdiri.
6. Laying, berbaring.

## Metodologi

Alur analisis dalam proyek ini terdiri atas tahapan berikut:

1. Memuat partisi data pelatihan dan pengujian resmi, termasuk fitur, label aktivitas, dan identitas subjek.
2. Memeriksa nilai hilang, observasi duplikat, konsistensi fitur, dan kemungkinan tumpang tindih subjek.
3. Melakukan analisis eksploratif terhadap distribusi aktivitas, distribusi subjek, dan korelasi fitur.
4. Mengoptimalkan hiperparameter XGBoost menggunakan 5-fold GroupKFold. Identitas subjek digunakan sebagai kelompok (*group*) dan Macro-F1 menjadi metrik optimasi.
5. Mengevaluasi model terpilih pada subjek dalam partisi pengujian resmi.
6. Menganalisis performa setiap kelas dan confusion matrix.
7. Menginterpretasikan model menggunakan feature importance bawaan XGBoost dan SHAP.
8. Mengevaluasi performa model secara terpisah untuk setiap subjek pengujian.
9. Menyimpan model terlatih dan metadata eksperimen.

## Hasil Utama

Berdasarkan output eksperimen yang tercatat di notebook, performa model pada data uji *subject-independent* adalah sebagai berikut.

| Metrik | Hasil |
|---|---:|
| Accuracy | 95,05% |
| Balanced Accuracy | 94,92% |
| Macro Precision | 95,19% |
| Macro Recall | 94,92% |
| Macro-F1 | 95,01% |
| Weighted F1 | 95,04% |

Nilai Macro-F1 validasi GroupKFold terbaik yang dilaporkan pada eksperimen adalah **0,9401**.

### Hasil Berdasarkan Kelas

| Aktivitas | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Walking | 94% | 99% | 97% |
| Walking Upstairs | 94% | 94% | 94% |
| Walking Downstairs | 99% | 93% | 96% |
| Sitting | 94% | 88% | 91% |
| Standing | 90% | 95% | 92% |
| Laying | 100% | 100% | 100% |

Hasil tersebut menunjukkan bahwa performa model berbeda antaraktivitas. Kelas Laying memperoleh F1-score tertinggi, sedangkan Sitting memiliki recall yang relatif lebih rendah. Hal ini menunjukkan bahwa sebagian observasi Sitting lebih sulit dikenali dengan tepat dibandingkan aktivitas lainnya.

Angka di atas merujuk pada output eksperimen yang tersedia di notebook. Hasil dapat berubah jika dataset, konfigurasi eksperimen, atau versi perangkat lunak berbeda.

## Interpretasi SHAP

Analisis SHAP menggunakan maksimal 500 observasi yang dipilih secara acak dari data pengujian dengan *random state* tetap. Kepentingan fitur global dihitung menggunakan rata-rata nilai absolut SHAP pada seluruh observasi sampel dan kelas aktivitas.

Sepuluh fitur dengan nilai rata-rata absolut SHAP tertinggi pada output eksperimen adalah:

| Fitur | Mean Absolute SHAP |
|---|---:|
| `f053_tGravityAcc-min()-X` | 0,5848 |
| `f041_tGravityAcc-mean()-X` | 0,3586 |
| `f303_fBodyAcc-bandsEnergy()-1,8` | 0,3181 |
| `f010_tBodyAcc-max()-X` | 0,2455 |
| `f054_tGravityAcc-min()-Y` | 0,2128 |
| `f038_tBodyAcc-correlation()-X,Y` | 0,1789 |
| `f090_tBodyAccJerk-max()-X` | 0,1714 |
| `f057_tGravityAcc-energy()-X` | 0,1546 |
| `f451_fBodyGyro-maxInds-Z` | 0,1452 |
| `f275_fBodyAcc-max()-X` | 0,1429 |

Nilai absolut SHAP menunjukkan besarnya kontribusi fitur terhadap keluaran model, bukan arah pengaruhnya. SHAP summary plot untuk setiap kelas memberikan informasi tambahan mengenai arah dan sebaran kontribusi fitur.

## Struktur Repository

```text
.
├── Subject_Independent_HAR_XGBoost_SHAP.ipynb
├── README.md
├── requirements.txt
├── .gitignore
└── data/
    └── UCI HAR Dataset.zip  (letakkan secara lokal, tidak dilacak Git)
```

Saat dijalankan, notebook membuat direktori `HAR_Results/` yang berisi tabel evaluasi, visualisasi, prediksi, nilai SHAP, file model, dan metadata eksperimen.

## Instalasi dan Penggunaan

Disarankan menggunakan Python versi 3.10 atau lebih baru.

### 1. Kloning repository

```bash
git clone <URL-repository-Anda>
cd <nama-repository>
```

### 2. Buat virtual environment

```bash
python -m venv .venv
```

Aktifkan environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

### 3. Instal dependensi

```bash
pip install -r requirements.txt
```

### 4. Siapkan dataset

Unduh dataset dari UCI dan simpan sebagai:

```text
data/UCI HAR Dataset.zip
```

### 5. Jalankan notebook

```bash
jupyter lab
```

Buka `Subject_Independent_HAR_XGBoost_SHAP.ipynb`, lalu jalankan seluruh sel secara berurutan dari awal hingga akhir.

## Reprodusibilitas

Beberapa pengaturan yang digunakan dalam eksperimen:

- `RANDOM_STATE = 42`.
- Validasi menggunakan `GroupKFold(n_splits=5)` dengan identitas subjek sebagai kelompok.
- Subjek pada data pengujian resmi tidak digunakan dalam pelatihan maupun pemilihan hiperparameter.
- Analisis SHAP menggunakan sampel maksimal 500 observasi uji dengan *random state* tetap.
- Notebook menyimpan model terbaik dan metadata eksperimen di dalam direktori `HAR_Results/`.

Metrik yang dilaporkan menggambarkan eksperimen ini. Hasil yang identik tidak dijamin pada seluruh versi perangkat lunak dan konfigurasi lingkungan.

## Batasan

- Eksperimen menggunakan fitur hasil ekstraksi yang disediakan dataset UCI, bukan melakukan ekstraksi fitur langsung dari sinyal sensor mentah.
- Evaluasi terbatas pada subjek dan kondisi perekaman yang tercakup dalam dataset.
- Interpretasi SHAP menjelaskan perilaku model yang telah dilatih. Hasilnya tidak membuktikan hubungan sebab-akibat antara fitur sensor dan aktivitas fisik.

## Referensi

Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). *A Public Domain Dataset for Human Activity Recognition Using Smartphones*. ESANN.

UCI Machine Learning Repository. *Human Activity Recognition Using Smartphones*. https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

## Lisensi

Proyek ini menggunakan MIT License. Kamu bebas menggunakan, menyalin, memodifikasi, dan mendistribusikan kode dalam proyek ini sesuai ketentuan lisensi.

Copyrigth © 2026 Safira Khoirulanisa Salsabila.

Lihat file [LICENSE](LICENSE) untuk membaca ketentuan lisensi secara lengkap.

