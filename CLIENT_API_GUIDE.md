# GS Training Server: руководство по API для клиентских разработчиков

Версия API: 1.0.0. Документ от 26.11.2026, сверен с кодом, который работает на production-сервере
(включая новый режим `external_lidar`). Аудитория: разработчики мобильного приложения (Object Scanner),
веб- и десктоп-клиентов, интеграций.

- Базовый адрес: `http://<SERVER>:8080`. Адрес выдаётся отдельно и может меняться: держите его в настройках,
  не зашивайте в код.
- Живая схема: `http://<SERVER>:8080/docs` (Swagger UI) и `http://<SERVER>:8080/openapi.json`.
- Все ответы в JSON, кроме скачивания файлов. Ошибки приходят как `{"detail": "текст"}` с HTTP-кодом 4xx/5xx.
- Авторизации нет: доступ ограничен только сетью. Не публикуйте адрес сервера.

## Содержание

1. [Что делает сервер](#1-что-делает-сервер)
2. [Быстрый старт](#2-быстрый-старт)
3. [Режимы: какой выбрать](#3-режимы-какой-выбрать)
4. [Жизненный цикл задачи](#4-жизненный-цикл-задачи)
5. [Справочник эндпоинтов](#5-справочник-эндпоинтов)
6. [Сценарии целиком](#6-сценарии-целиком)
7. [Параметры задачи](#7-параметры-задачи)
8. [Что получает клиент: форматы результатов](#8-что-получает-клиент-форматы-результатов)
9. [Ошибки и как на них реагировать](#9-ошибки-и-как-на-них-реагировать)
10. [Примеры кода: Python, JavaScript, Swift](#10-примеры-кода-python-javascript-swift)
11. [Подводные камни и чек-лист интеграции](#11-подводные-камни-и-чек-лист-интеграции)
12. [Что нового 26.11.2026](#12-что-нового-26112026)

---

## 1. Что делает сервер

Сервер принимает снимки сцены (и, если есть, облако точек или сырые кадры внешнего лидара), считает позы
камер через COLMAP или берёт готовые, обучает модель Gaussian Splatting (Brush) и отдаёт:

| Результат | Формат | Где взять |
|---|---|---|
| GS-модель | `.ply` (3DGS) | `GET /jobs/{id}/model` |
| Промежуточные модели | `.ply` | `GET /jobs/{id}/exports`, `/exports/{filename}` |
| Цветное облако точек лидара (режим `external_lidar`) | `.ply` (точки с цветом) | `GET /jobs/{id}/pointcloud` |
| Отчёт о калибровке лидара | JSON | `GET /jobs/{id}/lidar_report` |
| Видео-облёт модели (по запросу) | `.mp4` | `POST/GET /jobs/{id}/preview`, `/preview/download` |
| Стартовые ракурсы для вьюера | JSON | `GET /jobs/{id}/camera_positions` |

Важное про устройство:

- **Очередь из одного.** Задачи выполняются строго по одной. Новая задача ждёт в статусе `pending`/`uploaded`,
  пока не закончится текущая. Учитывайте это в UI: «в очереди» — нормальное состояние.
- **Ориентиры по времени** (по реальным задачам): 64 кадра в `colmap_images` — 20 минут, 562 кадра — 2.5 часа;
  `external_lidar` отдаёт облако через 11–17 минут (230 кадров и 45 кадров лидара — 11 минут, 114 и 111 — 17),
  GS-модель ещё через ~30 минут.
- **Нет докачки после перезапуска сервера:** задачи, прерванные перезапуском, начинаются заново автоматически.

---

## 2. Быстрый старт

### 2.1 Фото → GS-модель (`colmap_images`)

```bash
S=http://<SERVER>:8080
JOB=$(curl -s -X POST $S/jobs -H 'Content-Type: application/json' \
      -d '{"name":"my_scene","training_mode":"colmap_images"}' | jq -r .job_id)
curl -X POST $S/jobs/$JOB/upload -F "files=@img_0001.jpg" -F "files=@img_0002.jpg"   # пачками по 20-50
curl -X POST $S/jobs/$JOB/upload/complete                                            # старт обработки
curl $S/jobs/$JOB                                                                    # опрашивать до completed
curl -o my_scene.ply $S/jobs/$JOB/model
```

### 2.2 Скан Object Scanner с внешним лидаром → цветное облако + GS-модель (`external_lidar`, новое)

```bash
JOB=$(curl -s -X POST $S/jobs -H 'Content-Type: application/json' \
      -d '{"name":"GS_20261123_140527","training_mode":"external_lidar","lidar_config":{"train_gs":true}}' | jq -r .job_id)
curl -X POST $S/jobs/$JOB/upload -F "files=@images/frame_000000.jpg" ...            # кадры, пачками
curl -X POST $S/jobs/$JOB/scan_files -F "files=@transforms.json" \
     -F "files=@lidar_frames/000000_1795471527460627.txt" ...                        # transforms.json + кадры лидара
curl -X POST $S/jobs/$JOB/upload/complete
# ~через 11-17 минут (около 45 % прогресса):
curl -o cloud.ply $S/jobs/$JOB/pointcloud
# после completed:
curl -o model.ply $S/jobs/$JOB/model
```

### 2.3 Данные уже лежат на сервере (без загрузки)

```bash
curl -X POST $S/jobs -H 'Content-Type: application/json' \
  -d '{"name":"GS_20261123_140527","training_mode":"external_lidar","dataset_path":"/data/datasets/GS_20261123_140527_raw"}'
# задача сразу встаёт в очередь: /upload и /start не нужны
```

---

## 3. Режимы: какой выбрать

```
Скан Object Scanner с внешним лидаром (есть папка lidar_frames/)?  ──ДА──▶  external_lidar
Есть ТОЧНЫЕ позы камер из другого источника (лидар/IMU/SLAM) + цветное облако?
      ├─ ДА, и нужно добавить точек из фото ─────────────────────────────▶  hybrid_known_poses
      └─ ДА, обучать «как есть» ───────────────────────────────────────▶  pointcloud_only
Только фото, но есть своё облако точек вместо разреженного облака COLMAP? ─▶  hybrid_colmap_pointcloud
Только фото ──────────────────────────────────────────────────────────▶  colmap_images
```

| Режим | Позы камер | Что передаёт клиент | Загрузка по HTTP | Когда стартует | Результат |
|---|---|---|---|---|---|
| `colmap_images` | считает COLMAP | только фото | да: `/upload` | после `/upload/complete` | GS |
| `hybrid_colmap_pointcloud` | считает COLMAP | фото + `points3d.ply` | да: `/upload` + `/pointcloud` | после `/upload/complete` (облако — ДО него) | GS |
| `pointcloud_only` | из `transforms.json` датасета | `dataset_path` на сервере | нет | сразу при создании | GS |
| `hybrid_known_poses` | из `transforms.json` (не пересчитываются) | `dataset_path` на сервере | нет | сразу при создании | GS |
| **`external_lidar`** (новое) | COLMAP, приведённый к метрической системе ARKit | скан приложения: фото + `transforms.json` + `lidar_frames/*.txt` | да: `/upload` + `/scan_files`, либо `dataset_path` | после `/upload/complete`, либо сразу с `dataset_path` | цветное облако + (по умолчанию) GS |

Если `training_mode` не указан: `skip_colmap: true` → `pointcloud_only`, иначе → `colmap_images` (старое поведение).

**Что внутри `external_lidar`.** Сервер:
1. уточняет позы камеры через COLMAP и приводит их к метрам и гравитации ARKit;
2. сам находит, как лидар закреплён на телефоне, и сдвиг его часов (файл калибровки не нужен);
3. ставит каждую точку лидара по позе камеры на момент её съёмки, убирая смаз от движения телефона;
4. окрашивает точки по фотографиям с проверкой перекрытия;
5. по желанию обучает GS-модель на этом облаке и точках COLMAP.

---

## 4. Жизненный цикл задачи

### 4.1 Статусы

```
 POST /jobs
     │
     ▼
 pending ── POST /upload, /scan_files ──▶ uploading ── POST /upload/complete ──▶ uploaded
     │                                                                              │
     │  режимы с dataset_path: старт сразу при создании (или POST /start)             │ auto_start или POST /start
     └──────────────────────────────────┬───────────────────────────────────────────┘
                                        ▼
                                 colmap_running ───── ошибка ────▶ colmap_failed
                                        │
                                        ▼
                                  colmap_done
                                        │
                                        ▼
                                    training ─────── ошибка ────▶ training_failed
                                        │
                                        ▼
                                    completed

 pending / uploaded ── POST /cancel ──▶ cancelled
 ошибка проверки входных данных ──▶ failed
 colmap_failed / training_failed / failed / cancelled ── POST /restart ──▶ uploaded (и снова в очередь)
```

| Статус | Что значит для клиента |
|---|---|
| `pending` | создана; ждёт загрузки файлов или очереди |
| `uploading` | идёт загрузка |
| `uploaded` | загрузка завершена, ждёт очереди |
| `colmap_running` | первая половина обработки (COLMAP; в `external_lidar` — вся работа с облаком) |
| `colmap_done` | первая половина готова, ждёт обучения |
| `training` | обучение Brush |
| `completed` | готово |
| `colmap_failed`, `training_failed`, `failed` | ошибка; текст в `progress.error` |
| `cancelled` | отменена |

Конечные статусы: `completed`, `failed`, `colmap_failed`, `training_failed`, `cancelled`. Опрос можно
прекращать, когда пришёл любой из них.

### 4.2 Шкала прогресса (`progress.overall_progress`, 0–100)

```
0 ── 2 ── 5 ─────────────────────── 50 ───────────────────────────── 100
         │◀ COLMAP / подготовка  ▶│◀── Brush: 50 + 50·шаг/всего ──▶│
         5 = /upload/complete       50 = colmap_done                  100 = completed
```

Для `external_lidar` первая половина подробнее (сообщения начинаются с `External LiDAR:`):

| % | Сообщение | Что можно делать клиенту |
|---|---|---|
| 3 | reading the scan | — |
| 8 / 14 / 20 | COLMAP feature extraction / matching / mapper | — |
| 30 | camera poses and LiDAR calibration | — |
| **45** | coloured point cloud ready … | **скачивать облако** (`/pointcloud`) и отчёт (`/lidar_report`) |
| 50 | dataset ready … | дальше обучение 50–100 |
| 100 | completed | скачивать модель; с `train_gs: false` задача завершается сразу после 45 % |

Признак готовности облака надёжнее процентов: в `GET /jobs/{id}` появляется `config.outputs.lidar_pointcloud`.

### 4.3 Перезапуск сервера

Задачи в `colmap_running` и `training` после перезапуска сервиса возвращаются в `pending` и **начинаются заново**.
Клиенту ничего делать не нужно, но прогресс «откатится». Превью, которое рендерилось в этот момент, получит
`preview_status: failed` («Interrupted by server restart») — его нужно запросить снова.

---

## 5. Справочник эндпоинтов

### 5.0 Карта

```
Info      GET    /                                  имя, версия, ссылка на /docs
          GET    /status                            сводка сервера

Задачи    POST   /jobs                              создать задачу
          GET    /jobs                              список (status, limit ≤ 100, offset)
          GET    /jobs/{id}                         всё о задаче
          GET    /jobs/{id}/progress                только прогресс
          POST   /jobs/{id}/start                   запустить вручную (+ переопределения)
          POST   /jobs/{id}/cancel                  отменить
          POST   /jobs/{id}/restart                 перезапустить упавшую/отменённую
          DELETE /jobs/{id}                         удалить (не выполняющуюся)

Загрузка  POST   /jobs/{id}/upload                  фото пачкой (поле "files")
          POST   /jobs/{id}/upload/chunk            один большой файл по частям
          POST   /jobs/{id}/scan_files              НОВОЕ: transforms.json + кадры лидара (external_lidar)
          POST   /jobs/{id}/pointcloud              points3d.ply целиком (hybrid_colmap_pointcloud)
          POST   /jobs/{id}/pointcloud/chunk        points3d.ply по частям
          POST   /jobs/{id}/upload/complete         «загрузка закончена» → старт

Результат GET    /jobs/{id}/model                   GS-модель (.ply)
          GET    /jobs/{id}/model/info              сведения о модели
          GET    /jobs/{id}/exports                 все .ply задачи
          GET    /jobs/{id}/exports/{filename}      конкретный .ply
          GET    /jobs/{id}/pointcloud              НОВОЕ: цветное облако лидара (.ply)
          GET    /jobs/{id}/lidar_report            НОВОЕ: отчёт о калибровке (JSON)

Превью    POST   /jobs/{id}/preview                 заказать видео-облёт
          GET    /jobs/{id}/preview                 статус рендера
          GET    /jobs/{id}/preview/download        скачать .mp4
          GET    /jobs/{id}/camera_positions        удачные стартовые ракурсы

Realtime  WS     /jobs/{id}/ws                      поток обновлений
Логи      GET    /jobs/{id}/logs                    сейчас всегда пустой, не используйте
```

### 5.1 Info

**`GET /`** → `{"name": "GS Training Server", "version": "1.0.0", "docs": "/docs"}`

**`GET /status`** →
```json
{"status": "running", "version": "1.0.0", "active_jobs": 1, "queued_jobs": 1, "completed_jobs": 126,
 "gpu_available": true, "colmap_version": null, "brush_version": null}
```
`active_jobs` — задачи в `colmap_running`/`training`, `queued_jobs` — в `pending`/`uploaded` (включая те, что ещё
ждут загрузки). Удобно, чтобы показать пользователю «перед вами N задач». `gpu_available` берётся из настроек и
GPU не проверяет.

### 5.2 Создать задачу: `POST /jobs`

Тело (`application/json`):

| Поле | Тип | По умолчанию | Описание |
|---|---|---|---|
| `name` | строка 1–256 | **обязательно** | имя; из него строится имя скачиваемого файла `<name>_model.ply` |
| `training_mode` | строка | `null` | `colmap_images` / `pointcloud_only` / `hybrid_colmap_pointcloud` / `hybrid_known_poses` / `external_lidar` |
| `dataset_path` | строка | `null` | путь **на сервере** к датасету или скану (режимы без загрузки) |
| `pointcloud_path` | строка | `null` | путь на сервере к `points3d.ply` (`hybrid_colmap_pointcloud`, если не грузите через `/pointcloud`) |
| `auto_start` | bool | `true` | запускать обработку автоматически |
| `brush_config` | объект | `null` | параметры обучения, [7.1](#71-brush_config-обучение) |
| `colmap_config` | объект | `null` | параметры COLMAP, [7.2](#72-colmap_config) |
| `hybrid_config` | объект | `null` | параметры `hybrid_known_poses` (и датасета GS в `external_lidar`), [7.3](#73-hybrid_config) |
| `lidar_config` | объект | `null` | **новое**, параметры `external_lidar`, [7.4](#74-lidar_config-новое) |
| `skip_colmap` | bool | `false` | устаревший флаг (= `pointcloud_only`) |
| `description` | строка | `null` | принимается, но не сохраняется |

> ⚠️ Блоки `brush_config`, `colmap_config`, `hybrid_config`, `lidar_config` — поля **верхнего уровня** тела.
> Вложенный вариант `{"config": {"brush": {...}}}` сервер молча проигнорирует, и задача пойдёт с настройками по
> умолчанию. После создания проверьте, что ваши значения видны в `GET /jobs/{id}` → `config`.

Ответ:
```json
{"job_id": "dd233c56-ffb3-4306-9cb3-172c31dc2ccc",
 "upload_url": "http://<SERVER>:8080/jobs/dd233c56-.../upload",
 "websocket_url": "ws://<SERVER>:8080/jobs/dd233c56-.../ws"}
```

Примеры тел:
```jsonc
// фото -> GS
{"name": "scene", "training_mode": "colmap_images",
 "brush_config": {"total_steps": 30000, "max_resolution": 1920}}

// большой набор кадров: быстрее COLMAP
{"name": "scene", "training_mode": "colmap_images",
 "colmap_config": {"single_camera": true, "matcher_type": "sequential", "sequential_overlap": 20, "max_image_size": 1280}}

// фото + своё облако, старт вручную после загрузки облака
{"name": "scene", "training_mode": "hybrid_colmap_pointcloud", "auto_start": false}

// скан с внешним лидаром (загрузка по HTTP); только облако, без GS
{"name": "GS_20261123_140527", "training_mode": "external_lidar", "lidar_config": {"train_gs": false}}

// скан с внешним лидаром, уже лежащий на сервере
{"name": "GS_20261123_140527", "training_mode": "external_lidar",
 "dataset_path": "/data/datasets/GS_20261123_140527_raw"}

// известные позы + люди в кадре
{"name": "scan", "training_mode": "hybrid_known_poses", "dataset_path": "/data/datasets/MyScan",
 "hybrid_config": {"person_mask_enabled": true}}
```

Автостарт: в режимах `pointcloud_only`, `hybrid_known_poses`, `external_lidar` при `auto_start: true` и заданном
`dataset_path` задача встаёт в очередь сразу при создании. В остальных случаях — после `/upload/complete`.

### 5.3 Читать состояние

**`GET /jobs/{id}`** → `JobInfo`:
```json
{
  "job_id": "dd233c56-...",
  "name": "GS_20261123_140527",
  "status": "training",
  "progress": {"overall_progress": 71.4, "status": "training", "colmap": {...}, "training": {...},
               "message": "Step 12840/30000", "error": null},
  "created_at": "2026-11-24T10:43:20.511000",
  "updated_at": "2026-11-24T11:02:07.554000",
  "started_at": "2026-11-24T10:43:21.002000",
  "completed_at": null,
  "images_count": 230,
  "total_size_bytes": 80123456,
  "model_path": null,
  "model_size_bytes": null,
  "preview_status": "not_requested",
  "preview_error": null,
  "config": {"training_mode": "external_lidar", "brush": {...}, "colmap": {}, "hybrid_known_poses": {},
             "lidar": {"train_gs": true}, "dataset_path": "...", "auto_start": true,
             "outputs": {"lidar_pointcloud": "...", "lidar_report": "..."}}
}
```
Время в UTC, без суффикса `Z`. `config` — фактические настройки задачи (по ним и проверяйте, что ваши параметры
дошли). `config.outputs` появляется только в `external_lidar`, когда облако готово.

**`GET /jobs/{id}/progress`** → только объект `progress`:
```json
{
  "overall_progress": 71.4,
  "status": "training",
  "colmap": {"stage": "image_undistortion", "stage_progress": 100.0, "images_processed": 0, "total_images": 0,
             "features_extracted": 0, "matches_found": 0, "registered_images": 0, "points_3d": 0, "message": "Completed"},
  "training": {"current_step": 12840, "total_steps": 30000, "steps_per_second": 9.7, "elapsed_seconds": 1323.4,
               "eta_seconds": 1766.0, "current_loss": null, "psnr": null, "ssim": null, "splat_count": 1638948,
               "last_export_step": 10000, "last_export_path": ".../output/model_10000.ply"},
  "message": "Step 12840/30000",
  "error": null
}
```
`colmap.stage`: `feature_extraction` → `feature_matching` → `sparse_reconstruction` → `image_undistortion`.
Для ETA в UI используйте `training.eta_seconds`; до начала обучения его нет. Поля `colmap.*_processed`
заполняются не во всех режимах — опирайтесь на `overall_progress` и `message`.

**`GET /jobs?status=&limit=50&offset=0`** → `{"jobs": [JobInfo, ...], "total": N}`, новые сверху, `limit` ≤ 100.
⚠️ `total` — число задач **на этой странице**, а не всего.

### 5.4 Управлять задачей

| Запрос | Что делает | Ограничения |
|---|---|---|
| `POST /jobs/{id}/start` | ставит в очередь; тело необязательно: `training_mode`, `dataset_path`, `pointcloud_path`, `skip_colmap`, `brush_config` | только из `pending` / `uploaded` / `colmap_done`, иначе `400`. `brush_config` **сливается** с прежним; `colmap_config`, `hybrid_config`, `lidar_config` задаются только при создании |
| `POST /jobs/{id}/cancel` | ставит `cancelled` | надёжно для задачи в очереди. ⚠️ Уже идущий процесс COLMAP/Brush **не останавливается**, очередь освободится только когда он закончится |
| `POST /jobs/{id}/restart` | очищает результаты, ставит `uploaded` и в очередь | только из `colmap_failed` / `training_failed` / `failed` / `cancelled` |
| `DELETE /jobs/{id}` | удаляет задачу и все её файлы | `400` для `uploading` / `colmap_running` / `training`. Необратимо |

### 5.5 Загрузка файлов

Все загрузки — `multipart/form-data`. Принимаются только в статусах `pending` и `uploading`, иначе
`400 Job is not accepting uploads`.

**`POST /jobs/{id}/upload`** — фото пачкой, поле `files` (повторяется).
- Расширения: `.jpg .jpeg .png .bmp .tiff .tif .webp`. **Остальное молча пропускается**: проверяйте `uploaded`.
- Имя берётся без пути; файл с тем же именем перезаписывается (повторная отправка пачки безопасна).
- Рекомендуемо 20–50 файлов на запрос.
- Ответ: `{"uploaded": 25, "total_images": 75, "total_size_bytes": 31234567}` (`total_*` — по всей задаче).

**`POST /jobs/{id}/upload/chunk`** — один большой файл частями (для фото): поля формы `filename`, `chunk_index`
(с нуля), `total_chunks`, `chunk` (файл). Части можно слать в любом порядке и повторять. Ответы:
`{"status": "chunk_received", "chunk_index": 3, "received_chunks": 4, "total_chunks": 10}`, на последней —
`{"status": "complete", "filename": "big.jpg"}`.

**`POST /jobs/{id}/scan_files`** — **новое**, только для `external_lidar`. Поле `files` (повторяется):
- `transforms.json` из папки скана (как его сохранило приложение);
- кадры лидара `lidar_frames/<idx>_<unix_us>.txt` — **имена не менять**: из них берётся время для синхронизации
  с камерой. Слать пачками по 20–50;
- необязательно: `points.ply`, `lidar_frames.csv` (сохраняются, но не используются).

Остальное пропускается и перечисляется в `skipped`. Ответ:
```json
{"saved": {"transforms": 1, "lidar_frames": 24, "other": 0}, "skipped": [],
 "has_transforms": true, "total_lidar_frames": 45}
```
`400 scan_files is only for training_mode=external_lidar` — задача создана в другом режиме;
`400 This job reads its scan from dataset_path ...` — задача создана с `dataset_path`, загружать в неё нечего.

**`POST /jobs/{id}/pointcloud`** — `points3d.ply` целиком (поле `file`, только `.ply`) для
`hybrid_colmap_pointcloud`; **`/pointcloud/chunk`** — то же частями (поля как у `/upload/chunk`, `filename` на
`.ply`). Облако нужно загрузить **до** `/upload/complete`, иначе задача стартует без него и упадёт.

**`POST /jobs/{id}/upload/complete`** — «всё загружено». Считает фото, ставит `uploaded` и при `auto_start`
запускает обработку. Ответ: `{"status": "upload_complete", "images_count": 114, "total_size_bytes": 45219682}`.
Ошибки: `400 No images uploaded`; для `external_lidar` ещё `400 external_lidar: upload transforms.json via
/jobs/{id}/scan_files first` и `... upload the lidar_frames/*.txt files ...`.

### 5.6 Скачивание результатов

| Запрос | Что отдаёт | Когда доступно |
|---|---|---|
| `GET /jobs/{id}/model` | итоговая GS-модель, файл `<name>_model.ply` | `completed`; `404`, если модели нет (например, `external_lidar` с `train_gs: false`) |
| `GET /jobs/{id}/model/info` | `{"job_id", "model_path", "model_size_bytes", "format": "ply", "training_steps", "final_psnr", "final_ssim", "splat_count", "created_at", "download_url"}` | `completed`; `404`, если модели нет |
| `GET /jobs/{id}/exports` | `{"exports": [{"filename", "size_bytes", "created_at"}]}` — все `.ply` задачи: промежуточные `model_10000.ply`…, итоговая, `lidar_pointcloud.ply` | в любой момент |
| `GET /jobs/{id}/exports/{filename}` | конкретный `.ply` из списка | когда файл появился |
| `GET /jobs/{id}/pointcloud` | **новое**: цветное облако лидара, `<name>_lidar_pointcloud.ply` | `external_lidar`, с ~45 % прогресса (ещё во время обучения GS); до этого `404 Point cloud not ready` |
| `GET /jobs/{id}/lidar_report` | **новое**: отчёт о калибровке, JSON ([8.3](#83-отчёт-lidar_reportjson)) | вместе с облаком |

Файлы большие (облако 30–60 МБ, модель 250–550 МБ): скачивайте потоково, с возобновлением при обрыве
(HTTP Range не гарантирован — при ошибке начинайте заново).

### 5.7 Видео-превью и стартовые ракурсы

Превью **никогда не создаётся автоматически**: только по явному запросу, для `completed`-задачи.

**`POST /jobs/{id}/preview`**, тело необязательно:

| Поле | По умолчанию | Смысл |
|---|---|---|
| `num_waypoints` | 40 (2–200) | сколько реальных поз съёмки взять как опорные точки пути |
| `sub_steps` | 48 (1–120) | кадров между опорными точками; **это скорость облёта**, а не плавность: больше — медленнее |
| `path_smoothing` | 0.5 (0–1) | 0 — лететь по исходным позам, 1 — полностью сгладить путь (сглаживание само ослабевает у геометрии) |
| `fps` | 24 (1–60) | частота кадров видео |
| `resolution` | 960 (128–1920) | ширина видео, высота по пропорциям кадров |

Длительность ≈ `num_waypoints × sub_steps / fps` секунд (по умолчанию ~80 с). Чтобы видео было короче,
уменьшайте `sub_steps`, а не `fps`. Ответ сразу: `{"job_id", "status": "rendering", ...}`. `400` — задача не
завершена; `409` — превью уже рендерится (не повторяйте, просто опрашивайте).

**`GET /jobs/{id}/preview`** → `{"job_id", "status", "error", "download_url", "stats"}`, где `status`:
`not_requested` / `rendering` / `completed` / `failed`. Опрос раз в 5–10 с, рендер занимает минуты.
`stats`: `num_splats`, `num_frames`, `fps`, `duration_seconds`, `resolution`, `device`.

**`GET /jobs/{id}/preview/download`** — `.mp4` (кодек MPEG-4 Part 2, см. [8.4](#84-видео-и-ракурсы)); берите адрес из `download_url`.

**`GET /jobs/{id}/camera_positions?count=12`** (1–100) — хорошо разнесённые реальные позы съёмки, чтобы открыть
модель во вьюере с удачного ракурса. Синхронно и быстро. Ответ:
```json
{"job_id": "...", "convention": "...", "count": 8,
 "cameras": [{"position": [2.29, -1.72, 0.55], "forward": [-0.87, 0.46, 0.20], "up": [0.45, 0.54, 0.71],
              "right": [0.21, 0.70, -0.68], "quaternion_wxyz": [0.62, 0.47, 0.62, 0.10],
              "fov_x_deg": 40.7, "fov_y_deg": 66.8, "source_image": "frame_000013.jpg"}]}
```
Всё в мировой системе модели. Проще всего — look-at: `eye = position`, `target = position + forward`,
`up = up`. Кватернион: камера смотрит вдоль своей −Z, вверх +Y (как в three.js/WebGL/glTF);
в three.js `camera.quaternion.set(x, y, z, w)` — порядок другой, чем в `quaternion_wxyz`.

### 5.8 WebSocket: `ws://<SERVER>:8080/jobs/{id}/ws`

Сразу после подключения приходит `{"type": "initial", "job_id", "data": <JobInfo>, "timestamp"}`, затем события:

| `type` | `data` |
|---|---|
| `progress` | объект `progress` (как `GET /progress`) |
| `upload_complete` | `{"images_count", "total_size"}` |
| `completed` | `{"model_path", "model_size"}` |
| `error` | `{"error"}` |
| `cancelled` | `{"message"}` |
| `preview_completed` / `preview_failed` | сведения о превью |

Сервер раз в 30 с без сообщений шлёт текстовое `ping`; клиент может слать `ping` и получит `pong`.
WebSocket — удобство, а не гарантия: при обрыве переподключайтесь, а состояние сверяйте через `GET /jobs/{id}`.
Для мобильного клиента в фоне надёжнее простой опрос.

### 5.9 Логи

`GET /jobs/{id}/logs?tail=100` сейчас всегда возвращает `{"logs": []}`: не стройте на нём UI.

---

## 6. Сценарии целиком

### 6.1 Фото → GS (`colmap_images`)
1. `POST /jobs` с `training_mode: colmap_images`.
2. `POST /jobs/{id}/upload` пачками по 20–50; проверяйте `uploaded` в ответах.
3. `POST /jobs/{id}/upload/complete`.
4. Опрос `GET /jobs/{id}` раз в 10–30 с (или WebSocket) до конечного статуса.
5. `GET /jobs/{id}/model`. По желанию: `POST /preview`, `GET /camera_positions`.

### 6.2 Скан с внешним лидаром (`external_lidar`) — сценарий для приложения
1. `POST /jobs`: `{"name": "<папка скана>", "training_mode": "external_lidar", "lidar_config": {"train_gs": true}}`.
2. Кадры `images/*.jpg` → `POST /jobs/{id}/upload` пачками, **как есть** (EXIF не трогать и не поворачивать
   картинки: позы ARKit заданы для сохранённых пикселей).
3. `transforms.json` и все `lidar_frames/*.txt` → `POST /jobs/{id}/scan_files` пачками. Проверить в последнем
   ответе `has_transforms: true` и `total_lidar_frames` = числу файлов.
4. `POST /jobs/{id}/upload/complete`.
5. Опрос `GET /jobs/{id}`: когда появится `config.outputs.lidar_pointcloud` (~45 %), скачать
   `GET /jobs/{id}/pointcloud` и `GET /jobs/{id}/lidar_report` — пользователь может смотреть облако сразу.
6. После `completed` — `GET /jobs/{id}/model` (если `train_gs` не `false`).

Требования к скану: в `transforms.json` у каждого кадра должен быть `unix_timestamp_us`; кадры лидара должны по
времени попадать в съёмку камеры. Если лидар писал только часть съёмки (бывает), облако будет только для этой
части — это видно в отчёте (`lidar_time_coverage`), а GS-модель всё равно строится по всем кадрам.

### 6.3 Данные уже на сервере
`POST /jobs` с `dataset_path` и режимом `pointcloud_only`, `hybrid_known_poses` или `external_lidar` — задача
стартует сама. Структура папки: для `external_lidar` — как в скане приложения; для двух других — датасет
Nerfstudio (`transforms.json`, `points3d.ply`, плоская папка `images/`, см. SERVER_USER_MANUAL).

### 6.4 Фото + своё облако (`hybrid_colmap_pointcloud`)
`POST /jobs` с `auto_start: false` → фото в `/upload` → облако в `/pointcloud` (или `/pointcloud/chunk`) →
`/upload/complete` → `POST /jobs/{id}/start`.

### 6.5 После обучения
- Видео: `POST /preview` (тело `{}`), опрос `GET /preview`, затем `download_url`.
- Вьюер: `GET /camera_positions?count=8` → предложить пользователю 8 ракурсов.
- Промежуточные модели (например, для сравнения): `GET /exports`.

---

## 7. Параметры задачи

Все блоки необязательны; без них действуют настройки сервера по умолчанию.

### 7.1 `brush_config` (обучение)

| Ключ | По умолчанию | Смысл |
|---|---|---|
| `total_steps` | 30000 | шагов обучения (итоговый файл `model_<total_steps>.ply`) |
| `max_resolution` | 1920 | максимальная сторона кадра при обучении |
| `export_every` | 2500 | как часто сохранять промежуточную модель (на диске сервера; 10000 — экономнее) |
| `eval_every` | 1000 | как часто считать PSNR/SSIM |
| `growth_grad_threshold`, `growth_select_fraction`, `stop_growth_at`, `refine_every`, `max_splats`, `ssim_weight`, `opac_decay`, `scale_decay` | см. SERVER_USER_MANUAL 9.1 | тонкая настройка роста сплатов и регуляризации |
| `floater_filter_enabled` | `true` (в `external_lidar` — **`false`**) | фильтр «иголок» после обучения |
| `cluster_filter_enabled` | `true` (в `external_lidar` — **`false`**) | фильтр изолированных кластеров после обучения |
| `photo_consistency_filter_enabled` | `false` | экспериментальный фильтр, не включайте |

Про фильтры: они удаляют сплаты больше 15 медианных и оторванные кластеры. На сканах, где лидар не видел часть
комнаты, они стирают крупные сплаты белых стен, потолка и окон — эти места рендерятся чёрными. Поэтому в
`external_lidar` они по умолчанию выключены; включить можно явно. С включёнными фильтрами `/model` отдаёт
отфильтрованную модель (`model_30000_filtered.ply`), без них — `model_30000.ply`; обе видны в `/exports`.

### 7.2 `colmap_config`

| Ключ | По умолчанию | Режимы | Смысл |
|---|---|---|---|
| `use_gpu` | `true` | все с COLMAP | GPU для признаков и сопоставления |
| `camera_model` | `SIMPLE_RADIAL` | `colmap_images`, `hybrid_colmap_pointcloud` | модель камеры |
| `single_camera` | `false` | те же | `true`, если все кадры с одной камеры (обычно так) |
| `max_image_size` | 4500 | все с COLMAP | размер для SIFT; 1280 заметно ускоряет большие наборы |
| `matcher_type` | `exhaustive` (в `external_lidar`: exhaustive до 400 кадров, дальше sequential) | все | `exhaustive` / `sequential` / `spatial` / `vocab_tree` |
| `sequential_overlap` | — | `sequential` | сколько соседних кадров сопоставлять |
| `sequential_loop_detection` | `false` | `sequential` | поиск замыканий траектории |
| `selective_pose_refine_enabled` | `false` | `hybrid_known_poses` | частичное уточнение поз |

### 7.3 `hybrid_config`

Для `hybrid_known_poses`; в `external_lidar` действуют `overexposure_mask_enabled`, `overexposure_threshold`,
`init_scale_clamp_enabled`, `init_scale_clamp_percentile`.

| Ключ | По умолчанию | Смысл |
|---|---|---|
| `overexposure_mask_enabled` | `true` | не учить модель на пересвеченных пикселях (окна, лампы) |
| `overexposure_threshold` | 250 | порог яркости пересвета |
| `person_mask_enabled` | `false` | маски людей (DeepLabV3): убирают «призраков» прохожих; +3 мин |
| `person_mask_dilate_px` | 25 | расширение маски человека |
| `init_scale_clamp_enabled` | `true` | ограничивать начальный размер сплатов плотностью облака |
| `colmap_min_track_length`, `sor_k`, `sor_std_ratio`, `colmap_priority_radius*`, `init_scale_clamp_percentile` | см. SERVER_USER_MANUAL 9.4 | тонкая настройка слияния облаков |

### 7.4 `lidar_config` (новое)

Только для `external_lidar`.

| Ключ | По умолчанию | Смысл |
|---|---|---|
| `train_gs` | `true` | `false` — остановиться на цветном облаке: задача `completed` на ~45 %, модели нет |
| `init_points` | `"seen"` | старт GS: точки лидара, которые видела хоть одна камера; `"all"` — все точки (невидимые окрашены по соседям): +0.2 дБ при вдвое большем файле модели |
| `min_range_m` / `max_range_m` | 0.3 / нет | отсечь слишком близкие / далёкие точки лидара, м |
| `min_registered_fraction` | 0.3 | если COLMAP зарегистрировал меньшую долю кадров, берутся позы ARKit |
| `max_init_points` | 3 000 000 | предел стартового облака GS (прореживание по вокселям); больше ~11.9 млн точек Brush не принимает вовсе (`BufferTooBig`) |
| `calib_max_frames` | 80 | калибровка по стольким равномерно взятым кадрам лидара; в облако идут все кадры |
| `colmap_max_rotation_deg`, `colmap_max_centre_m`, `colmap_max_focal_ratio_error` | 5 / 0.25 / 0.15 | если COLMAP явно расходится с ARKit или его фокусные расстояния неправдоподобны, берутся позы ARKit (видно в отчёте: `poses.pose_source`) |
| `rotation_samples`, `sweep_s_candidates`, `offset_s_candidates`, `sift_max_features`, `sor_k`, `sor_std_ratio`, `colmap_min_track_length` | см. SERVER_USER_MANUAL 9.5 | тонкая настройка калибровки; обычно не трогать |

---

## 8. Что получает клиент: форматы результатов

### 8.1 GS-модель (`/model`)
Стандартный 3DGS `.ply` (binary little-endian): `x, y, z`, `f_dc_0..2`, `f_rest_0..44` (SH степени 3),
`opacity` (до сигмоиды), `scale_0..2` (логарифм), `rot_0..3` (кватернион, порядок w, x, y, z). Открывается любым вьюером
Gaussian Splatting. Размер 100–550 МБ (≈ 240 байт на сплат).

Система координат модели:
- `colmap_images`, `hybrid_colmap_pointcloud`: система COLMAP — произвольные масштаб и ориентация;
- `pointcloud_only`, `hybrid_known_poses`: система поз датасета;
- `external_lidar`: **мир ARKit**, метры, ось +Y вверх — та же, что у облака лидара, поэтому модель и облако
  совпадают без выравнивания.

### 8.2 Цветное облако лидара (`/pointcloud`)
Binary little-endian PLY: `x, y, z` (float32, метры, мир ARKit, +Y вверх) и `red, green, blue` (uchar).
Точки, которые не видела ни одна камера, серые (128, 128, 128). 1–2.5 млн точек, 30–60 МБ. Открывается
CloudCompare, MeshLab, Open3D, Blender и т. п.

### 8.3 Отчёт (`/lidar_report.json`)

| Поле | Смысл |
|---|---|
| `frames`, `lidar_frames`, `lidar_frames_used` | кадров камеры, кадров лидара, использовано кадров лидара |
| `lidar_time_coverage` | какую долю съёмки по времени покрывает лидар (0–1); 0.18 значит «лидар писал первые 18 % съёмки» |
| `poses.pose_source` | `colmap in the ARKit frame` или `arkit (...)`, если COLMAP не справился |
| `poses.colmap_registered`, `frames_filled_from_arkit` | сколько кадров зарегистрировал COLMAP, скольким досталась поза ARKit с поправкой |
| `poses.colmap_vs_arkit_centre_cm`, `..._rotation_deg` | насколько расходятся COLMAP и ARKit (норма: единицы см, < 2°) |
| `calibration.sharpness_cm.median` | **главная метрика качества облака**: расстояние от точки до поверхности соседних кадров. Норма 0.5–2 см; больше 3 см — облако «двоится». Считается по всем кадрам лидара (в отчётах до вечера 10.12.2026 — только по кадрам калибровки, на длинных сканах примерно вдвое выше) |
| `calibration.sharpness_without_deskew_cm` | то же без учёта движения во время развёртки (для сравнения) |
| `calibration.matrix_lidar_to_camera`, `lever_arm_cm`, `clock_offset_s`, `sweep_s` | найденная калибровка крепления и времени |
| `points.after_outlier_removal`, `seen_by_a_frame_pct` | точек в облаке, доля окрашенных по фото |
| `gs_init` | сколько точек лидара и COLMAP пошло в старт GS (только с `train_gs`) |
| `seconds_to_cloud` | время до готовности облака |

### 8.4 Видео и ракурсы
`.mp4` с кодеком **MPEG-4 Part 2** (`mp4v`), ширина `resolution`. ⚠️ Браузеры (`<video>`) и AVPlayer на iOS
такой кодек на этих разрешениях обычно не воспроизводят: перекодируйте в H.264 на своей стороне (например,
`ffmpeg -i preview.mp4 -c:v libx264 -pix_fmt yuv420p out.mp4`) или используйте плеер с поддержкой MPEG-4 Part 2.
Ракурсы — в системе координат модели (см. 5.7).

---

## 9. Ошибки и как на них реагировать

| Код / текст | Когда | Что делать клиенту |
|---|---|---|
| `404 Job not found` | неверный `job_id` или задача удалена | убрать из списка |
| `400 Job is not accepting uploads` | загрузка после `/upload/complete` или в чужом статусе | не досылать; при необходимости создать новую задачу |
| `400 No images uploaded` | `/upload/complete` без фото | проверить, что фото дошли (`uploaded` в ответах) |
| `400 external_lidar: upload transforms.json ...` / `... lidar_frames ...` | не загружены файлы скана | дослать через `/scan_files`, повторить `/upload/complete` |
| `400 scan_files is only for training_mode=external_lidar` | `/scan_files` в другом режиме | создать задачу с `external_lidar` |
| `400 This job reads its scan from dataset_path ...` | `/scan_files` в задачу, созданную с `dataset_path` | ничего не досылать: такая задача берёт скан с диска сервера |
| `400 external_lidar: no transforms.json in dataset_path ...` | `POST /jobs` с неверным `dataset_path` | проверить путь к папке скана на сервере |
| `422` с `detail` в виде списка | тело запроса не прошло проверку (например, неизвестный `training_mode`) | исправить запрос; в `detail[].msg` указано, что не так |
| `400 Cannot start job (invalid status)` | `/start` в неподходящем статусе | ничего; задача уже идёт или завершена |
| `400 Training not completed` | `/model`, `/preview`, `/camera_positions` до `completed` | дождаться `completed` |
| `404 Model file not found` / `This job produced no GS model` | модели нет (`train_gs: false`) или файл удалён | для облака использовать `/pointcloud` |
| `404 Point cloud not ready` | облако ещё не готово или режим не `external_lidar` | ждать `config.outputs.lidar_pointcloud` |
| `409 A preview render is already in progress` | повторный заказ превью | опрашивать `GET /preview` |
| статус `colmap_failed` / `training_failed` / `failed` | ошибка обработки; текст в `progress.error` | показать текст; `POST /restart` или новая задача |
| `5xx`, обрыв соединения | сеть, перезапуск сервера | повторить запрос с паузой (экспоненциальная задержка) |

Типичные тексты `progress.error` в `external_lidar`: «no LiDAR frames ... in .../lidar_frames», «N frames in
transforms.json have no unix_timestamp_us», «only N LiDAR frames fall inside the camera's time span» — это
проблемы самого скана, повтор не поможет.

---

## 10. Примеры кода: Python, JavaScript, Swift

### 10.1 Python (requests): скан с лидаром целиком

Готовый скрипт: `tools/client/submit_lidar_scan.py <папка скана> --wait --out results/`
(`--cloud-only`, `--server-path` для данных на сервере). Суть:

```python
import json, time, requests
from pathlib import Path

S = "http://<SERVER>:8080"
scan = Path("GS_20261123_140527")

job_id = requests.post(f"{S}/jobs", json={
    "name": scan.name, "training_mode": "external_lidar", "lidar_config": {"train_gs": True},
}).json()["job_id"]

def post_files(url, paths, batch=25):
    for i in range(0, len(paths), batch):
        files = [("files", (p.name, open(p, "rb"))) for p in paths[i:i + batch]]
        r = requests.post(url, files=files, timeout=600)
        for _, (_, f) in files: f.close()
        r.raise_for_status()
    return r.json()

post_files(f"{S}/jobs/{job_id}/upload", sorted((scan / "images").glob("*.jpg")))
info = post_files(f"{S}/jobs/{job_id}/scan_files",
                  [scan / "transforms.json"] + sorted((scan / "lidar_frames").glob("*.txt")))
assert info["has_transforms"] and info["total_lidar_frames"] > 0
requests.post(f"{S}/jobs/{job_id}/upload/complete").raise_for_status()

cloud_done = False
while True:
    j = requests.get(f"{S}/jobs/{job_id}").json()
    if not cloud_done and (j["config"].get("outputs") or {}).get("lidar_pointcloud"):
        Path("cloud.ply").write_bytes(requests.get(f"{S}/jobs/{job_id}/pointcloud").content)
        cloud_done = True
    if j["status"] in ("completed", "failed", "colmap_failed", "training_failed", "cancelled"):
        break
    time.sleep(30)
if j["status"] == "completed" and j["model_path"]:
    with requests.get(f"{S}/jobs/{job_id}/model", stream=True) as r, open("model.ply", "wb") as f:
        for chunk in r.iter_content(1 << 20): f.write(chunk)
```

### 10.2 JavaScript / TypeScript (fetch)

```javascript
const S = "http://<SERVER>:8080";

async function createJob(body) {
  const r = await fetch(`${S}/jobs`, { method: "POST", headers: { "Content-Type": "application/json" },
                                       body: JSON.stringify(body) });
  if (!r.ok) throw new Error((await r.json()).detail);
  return (await r.json()).job_id;
}

async function uploadBatch(jobId, endpoint, files /* File[] */) {
  const form = new FormData();
  for (const f of files) form.append("files", f, f.name);
  const r = await fetch(`${S}/jobs/${jobId}/${endpoint}`, { method: "POST", body: form });
  if (!r.ok) throw new Error((await r.json()).detail);
  return r.json();
}

async function waitFor(jobId, onUpdate) {
  const done = new Set(["completed", "failed", "colmap_failed", "training_failed", "cancelled"]);
  while (true) {
    const job = await (await fetch(`${S}/jobs/${jobId}`)).json();
    onUpdate(job); // job.progress.overall_progress, job.progress.message, job.config.outputs
    if (done.has(job.status)) return job;
    await new Promise(res => setTimeout(res, 15000));
  }
}

// external_lidar:
// const id = await createJob({ name: "GS_...", training_mode: "external_lidar" });
// for (const batch of chunk(images, 25)) await uploadBatch(id, "upload", batch);
// for (const batch of chunk([transforms, ...lidarFrames], 25)) await uploadBatch(id, "scan_files", batch);
// await fetch(`${S}/jobs/${id}/upload/complete`, { method: "POST" });
// const job = await waitFor(id, j => render(j));
```

### 10.3 Swift (URLSession) — загрузка пачки файлов для приложения

```swift
import Foundation

struct GSClient {
    let base: URL   // http://<SERVER>:8080

    func createJob(name: String, mode: String, lidarConfig: [String: Any]? = nil) async throws -> String {
        var req = URLRequest(url: base.appendingPathComponent("jobs"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        var body: [String: Any] = ["name": name, "training_mode": mode]
        if let lidarConfig { body["lidar_config"] = lidarConfig }
        req.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (data, resp) = try await URLSession.shared.data(for: req)
        try Self.check(resp, data)
        return (try JSONSerialization.jsonObject(with: data) as! [String: Any])["job_id"] as! String
    }

    /// endpoint: "upload" for images, "scan_files" for transforms.json + lidar_frames/*.txt
    func uploadBatch(jobId: String, endpoint: String, files: [URL]) async throws -> [String: Any] {
        let boundary = "gs-\(UUID().uuidString)"
        var req = URLRequest(url: base.appendingPathComponent("jobs/\(jobId)/\(endpoint)"))
        req.httpMethod = "POST"
        req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        req.timeoutInterval = 600
        var body = Data()
        for file in files {   // send the file bytes unchanged: no re-encoding, EXIF kept
            body.append("--\(boundary)\r\n".data(using: .utf8)!)
            body.append("Content-Disposition: form-data; name=\"files\"; filename=\"\(file.lastPathComponent)\"\r\n".data(using: .utf8)!)
            body.append("Content-Type: application/octet-stream\r\n\r\n".data(using: .utf8)!)
            body.append(try Data(contentsOf: file))
            body.append("\r\n".data(using: .utf8)!)
        }
        body.append("--\(boundary)--\r\n".data(using: .utf8)!)
        let (data, resp) = try await URLSession.shared.upload(for: req, from: body)
        try Self.check(resp, data)
        return try JSONSerialization.jsonObject(with: data) as! [String: Any]
    }

    func completeUpload(jobId: String) async throws {
        var req = URLRequest(url: base.appendingPathComponent("jobs/\(jobId)/upload/complete"))
        req.httpMethod = "POST"
        let (data, resp) = try await URLSession.shared.data(for: req)
        try Self.check(resp, data)
    }

    static func check(_ resp: URLResponse, _ data: Data) throws {
        guard let http = resp as? HTTPURLResponse, (200..<300).contains(http.statusCode) else {
            let detail = (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["detail"] ?? "unknown error"
            throw NSError(domain: "GSServer", code: (resp as? HTTPURLResponse)?.statusCode ?? -1,
                          userInfo: [NSLocalizedDescriptionKey: "\(detail)"])
        }
    }
}

// Scan with the external LiDAR:
// let c = GSClient(base: URL(string: "http://<SERVER>:8080")!)
// let id = try await c.createJob(name: scanFolder.lastPathComponent, mode: "external_lidar",
//                                lidarConfig: ["train_gs": true])
// for batch in images.chunked(25) { _ = try await c.uploadBatch(jobId: id, endpoint: "upload", files: batch) }
// for batch in ([transformsURL] + lidarFrames).chunked(25) {
//     _ = try await c.uploadBatch(jobId: id, endpoint: "scan_files", files: batch) }
// try await c.completeUpload(jobId: id)
// then poll GET /jobs/{id}; download /pointcloud when config.outputs.lidar_pointcloud appears, /model at completed
```

Для фоновой загрузки на iOS используйте `URLSession` с background-конфигурацией и `uploadTask(with:fromFile:)`:
соберите тело multipart во временный файл, тогда загрузка переживёт сворачивание приложения.

### 10.4 cURL: шпаргалка

```bash
S=http://<SERVER>:8080
curl $S/status
curl "$S/jobs?limit=10"
curl $S/jobs/$JOB/progress
curl -X POST $S/jobs/$JOB/cancel
curl -X POST $S/jobs/$JOB/restart
curl $S/jobs/$JOB/exports
curl -o model_10000.ply $S/jobs/$JOB/exports/model_10000.ply
curl $S/jobs/$JOB/lidar_report
curl -X POST $S/jobs/$JOB/preview -H 'Content-Type: application/json' -d '{"sub_steps": 24}'
curl -o preview.mp4 $S/jobs/$JOB/preview/download
curl "$S/jobs/$JOB/camera_positions?count=8"
```

---

## 11. Подводные камни и чек-лист интеграции

1. **Конфиги — поля верхнего уровня.** Проверяйте `GET /jobs/{id}` → `config` после создания.
2. **Неподдерживаемые файлы в `/upload` пропускаются молча.** Сверяйте `uploaded` с отправленным.
3. **Скан с лидаром отправляйте как есть.** Не поворачивайте кадры, не пересжимайте, не переименовывайте кадры
   лидара; `transforms.json` — оригинальный.
4. **Очередь из одного.** Показывайте позицию в очереди (`/status` → `queued_jobs`) и не создавайте дубликаты
   задач «на всякий случай».
5. **Отмена не останавливает идущий процесс.** После `/cancel` сервер может ещё долго быть занят.
6. **Опрос:** раз в 10–30 с; превью — раз в 5–10 с. Не чаще.
7. **Большие файлы:** потоковое скачивание, таймауты от 10 минут, повтор при обрыве.
8. **Время в ответах — UTC без `Z`.**
9. **`total` в `GET /jobs` — размер страницы.**
10. **Нет авторизации.** Адрес сервера держите в конфигурации, наружу не публикуйте.
11. **Модели и облака задач хранятся на диске сервера**, но место не бесконечно: скачивайте результаты
    к себе, не рассчитывайте на сервер как на архив.
12. **PSNR в прогрессе** считается на обучающих кадрах и не показывает качество с новых ракурсов: не выдавайте
    его пользователю как оценку качества.

Минимальный чек-лист перед релизом клиента:
- [ ] создание задачи с нужным режимом и проверка `config`;
- [ ] загрузка пачками с проверкой ответов и повтором при сбое;
- [ ] `/upload/complete` и обработка его `400`;
- [ ] опрос до конечного статуса, показ `progress.message` и `overall_progress`;
- [ ] `external_lidar`: скачивание облака по `config.outputs.lidar_pointcloud`, до конца обучения;
- [ ] скачивание модели после `completed`, `404` при `train_gs: false`;
- [ ] показ `progress.error` при ошибке и кнопка «перезапустить» (`/restart`).

---

## 12. Что нового 26.11.2026

- Режим **`external_lidar`** для сканов Object Scanner с внешним лидаром: цветное облако точек лидара, отчёт о
  калибровке и (по умолчанию) GS-модель в той же системе координат.
- Эндпоинты: `POST /jobs/{id}/scan_files`, `GET /jobs/{id}/pointcloud`, `GET /jobs/{id}/lidar_report`.
- Поле `lidar_config` в `POST /jobs` (`train_gs`, `init_points`, …).
- В `GET /jobs/{id}` → `config.outputs` с путями облака и отчёта для `external_lidar`.
- В режиме `external_lidar` фильтры после обучения по умолчанию выключены (`floater_filter_enabled`,
  `cluster_filter_enabled` = `false` в `config.brush`); в остальных режимах всё по-прежнему.
- `GET /jobs/{id}/model/info` отвечает `404`, если у задачи нет GS-модели (раньше — ошибка сервера).

Совместимость: старые клиенты продолжают работать без изменений; новые поля в ответах можно игнорировать.
