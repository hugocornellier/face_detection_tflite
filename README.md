<h1 align="center">face_detection_tflite</h1>

<p align="center">
<a href="https://flutter.dev"><img src="https://img.shields.io/badge/Platform-Flutter-02569B?logo=flutter" alt="Platform"></a>
<a href="https://dart.dev"><img src="https://img.shields.io/badge/language-Dart-blue" alt="Language: Dart"></a>
<br>
<a href="https://pub.dev/packages/face_detection_tflite"><img src="https://img.shields.io/pub/v/face_detection_tflite?label=pub.dev&labelColor=333940&logo=dart" alt="Pub Version"></a>
<a href="https://pub.dev/packages/face_detection_tflite/score"><img src="https://img.shields.io/pub/points/face_detection_tflite?color=2E8B57&label=pub%20points" alt="pub points"></a>
<a href="https://github.com/hugocornellier/face_detection_tflite/actions/workflows/build.yml"><img src="https://github.com/hugocornellier/face_detection_tflite/actions/workflows/build.yml/badge.svg" alt="CI"></a>
<a href="https://github.com/hugocornellier/face_detection_tflite/actions/workflows/integration.yml"><img src="https://github.com/hugocornellier/face_detection_tflite/actions/workflows/integration.yml/badge.svg" alt="Tests"></a>
<a href="https://github.com/hugocornellier/face_detection_tflite/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-007A88.svg?logo=apache" alt="License"></a>
</p>

Flutter implementation of Google's MediaPipe face and facial landmark detection models using LiteRT (formerly TensorFlow Lite).
Runs 100% offline/on-device. Highly performant: full detection runs in ~8ms per face, with a fast mode around 3.5ms. All work on a background isolate so the UI thread is never blocked.

Dart code: Apache 2.0. Model files have their own licences and are not part of the pub.dev package: see [Getting the models](#getting-the-models) and [Model sources and licences](#model-sources-and-licences).

> **~5.5x faster than Google ML Kit** on equivalent face detection tasks ([benchmark source](example/integration_test/mlkit_benchmark_test.dart))<sup>[†](#mlkit-comparison-benchmark)</sup>

<p align="center">
  <img src="assets/demos/mesh-iris-portrait.webp" alt="On-device 468-point face mesh with iris and eye tracking and head pose" width="760"><br>
  <sub><i>468-point face mesh, iris + eye tracking and head pose, fully on-device</i></sub>
</p>
<p align="center">
  <img src="assets/demos/detection-and-segmentation.webp" alt="Full detection (left) and 6-class segmentation (right) of the same clip, frame-locked" width="880"><br>
  <sub><i>Full detection (left) and 6-class segmentation (right), same clip</i></sub>
</p>

## Features

- On-device face detection, runs fully offline
- Face landmarks, bounding boxes & eye tracking (iris + 71-point eye mesh)
- 468 point mesh with 3D depth information (x, y, z coordinates)
- Head pose: pitch, yaw & roll Euler angles (ML Kit compatible conventions)
- Face classification: smile probability + per-eye open probability (ML Kit compatible), plus all 52 MediaPipe blendshape coefficients
- Optional temporal tracking: stable `trackingId` values across sequential video frames
- Named face contours (ML Kit `FaceContourType` compatible): face oval, eyebrows, eyes, lips, nose and cheeks, derived from the mesh
- Selfie segmentation: separate person from background, or use multiclass model for 6-class body part segmentation (hair, face, body, clothes, etc.)
- Face recognition (embeddings): identify/compare faces across images
- Truly cross-platform: compatible with Android, iOS, macOS, Windows, Linux and Web
- Full [example](https://pub.dev/packages/face_detection_tflite/example) app (for native platforms) that illustrates how to detect and render results on images
  - Includes demo for bounding boxes, facial mesh, landmarks and eye/iris tracking.
- The <a href="https://github.com/hugocornellier/face_detection_tflite/blob/main/example_web/lib/main.dart" target="_blank">web example</a> provides a complete web demo

## Quick Start

First bundle the models your app uses (see [Getting the models](#getting-the-models)):

```bash
dart run face_detection_tflite:download_models
```

```dart
import 'package:face_detection_tflite/face_detection_tflite.dart';

Future main() async {
  // Initialize detector, run inference on image
  FaceDetector fd = await FaceDetector.create();
  List<Face> faces = await fd.detectFacesFromFilepath('path/to/image.jpg');

  // Iterate through detected faces
  for (final face in faces) {
    final boundingBox = face.boundingBox;
    final landmarks = face.landmarks;
    final mesh = face.mesh;
    final eyes = face.eyes;
  }

  await fd.dispose();
}
```

Already have bytes (from the network etc.)? Use `detectFacesFromBytes(imageBytes)`. For live camera streams, use `detectFacesFromCameraImage(...)` (keeps all OpenCV work off the UI thread, see below). For a pre-decoded `cv.Mat`, use `detectFacesFromMat(mat)`.

### Detection entry points

Pick the method that matches the input you already have. Each returns `Future<List<Face>>`:

| Input you have | Method | Input type | Example |
|----------------|--------|------------|---------|
| Image file on disk | `detectFacesFromFilepath` | `String` | shown above |
| Encoded image bytes (e.g. from the network) | `detectFacesFromBytes` | `Uint8List` (encoded JPEG/PNG) | [Encoded Image Bytes Example](#encoded-image-bytes-example) |
| Decoded OpenCV matrix | `detectFacesFromMat` | `cv.Mat` | [Direct Mat Example](#direct-mat-example) |
| Raw pixel bytes (+ width/height) | `detectFacesFromMatBytes` | `Uint8List` (raw BGR pixels) | [Raw Pixel Bytes Example](#raw-pixel-bytes-example) |
| Live camera frame | `detectFacesFromCameraImage` | `CameraImage` | [Live Camera Detection](#live-camera-detection) |

> `detectFacesFromBytes` decodes a compressed image file; `detectFacesFromMatBytes` takes already-decoded pixels and so requires `width`/`height`. Same `Uint8List` type, different content.

## Getting the models

The package ships no model files. By default your app bundles the models it
uses at build time, and `initialize()` reads them from the app's assets with no
network at runtime. Runtime downloads are opt-in.

| File | Size | Needed for |
|------|------|------------|
| `face_detection_back.tflite` | 0.3 MB | `FaceDetectionModel.backCamera` (the default) |
| `face_detection_front.tflite` | 0.2 MB | `FaceDetectionModel.frontCamera` |
| `face_detection_short_range.tflite` | 0.2 MB | `FaceDetectionModel.shortRange` |
| `face_detection_full_range.tflite` | 1.1 MB | `FaceDetectionModel.full` |
| `face_detection_full_range_sparse.tflite` | 0.7 MB | `FaceDetectionModel.fullSparse` |
| `face_landmark.tflite` | 2.4 MB | `standard` and `full` modes (mesh) |
| `iris_landmark.tflite` | 2.6 MB | `full` mode (iris, eye mesh) |
| `face_blendshapes.tflite` | 1.0 MB | `full` mode (blendshapes, smile and eye-open probabilities) |
| `intel0095_float32.tflite` | 4.5 MB | face embeddings (`getFaceEmbedding` and friends) |
| `selfie_segmenter.tflite` | 0.2 MB | `SegmentationModel.general` (the default) |
| `selfie_segmenter_landscape.tflite` | 0.3 MB | `SegmentationModel.landscape` |
| `selfie_multiclass.tflite` | 16.4 MB | `SegmentationModel.multiclass` |

Models load lazily: `initialize()` loads the detection model, the mesh, iris
and blendshape models load on the first `standard` or `full` call, the
segmentation model on `initializeSegmentation()` (or `withSegmentation: true`),
and the embedding model on the first embedding call.
`FaceDetector.modelFilesFor(model: ..., mode: ..., withSegmentation: ...,
segmentationModel: ..., withEmbedding: ...)` returns the files a configuration
needs, and `dart run face_detection_tflite:download_models --list` prints the
table with SHA-256 sums. Each file's source and licence is in
[Model sources and licences](#model-sources-and-licences).

The files come from the
[`models-v2` release](https://github.com/hugocornellier/face_detection_tflite/releases/tag/models-v2),
with the same files on
[Hugging Face](https://huggingface.co/hugocornellier/face_detection_tflite-models)
as a backup host. Every file is checked against its SHA-256, whichever host
served it.

**A. Bundled, chosen for you (the default)**

From your app's root folder:

```bash
dart run face_detection_tflite:download_models
```

The command scans your `lib/` for the face_detection_tflite API you use
(`FaceDetector.create`, `FaceDetectionModel.frontCamera`, `withSegmentation:
true`, `getFaceEmbedding`, ...), prints what it found and why, downloads only
those files into `assets/face_detection_tflite/models/` and adds that folder to
your `pubspec.yaml` assets (`--no-pubspec` to skip). When a choice is not a
constant (for example `model: userChoice`), it bundles every model that choice
could need. Then:

```dart
final detector = await FaceDetector.create(); // = models: FaceModels.bundled()
```

Run the command again whenever you change which models your code uses.

**B. Bundled, chosen by you**

```bash
dart run face_detection_tflite:download_models --models face_detection_back.tflite,face_landmark.tflite
# or every file:
dart run face_detection_tflite:download_models --all
```

The runtime code is the same as A. Asking for a model that was not bundled
throws a `FaceModelException` with reason `notBundled`, whose message gives the
exact command and `pubspec.yaml` line that add it.

**C. Downloaded at runtime**

No build step. The files are downloaded on first use (or when you call
`download`), checked and cached in the app's data folder (browser storage on the web;
see [Where downloads are stored](#where-downloads-are-stored)):

```dart
final models = FaceModels.download();
final files = FaceDetector.modelFilesFor(withEmbedding: true);
if ((await models.missing(files)).isNotEmpty) {
  await models.download(files, onProgress: (p) {
    print('${p.file}: ${(p.fraction * 100).round()}%'); // reaches 1.0
  });
}
final detector = await FaceDetector.create(models: models);
// models.isAvailable(file), models.remove(file), models.clearCache()
```

Every option of `FaceModels.download()` (your own hosts, retries, timeout, cache
folder, your own HTTP client) is in
[Runtime download options](#runtime-download-options).

**D. Some bundled, some downloaded, the rest excluded**

Bundle what every user needs (the `--models` line of B, or A), download the
embedding model only for users who turn on face recognition, and never fetch
anything else:

```dart
final models = FaceModels.bundledThenDownload(
  allowedModels: {'intel0095_float32.tflite'},
);
final detector = await FaceDetector.create(models: models);
```

Bundled files are read from the assets; files in `allowedModels` are
downloaded as in C. Anything else fails at once with reason `notAllowed`,
without touching the network.

**Your own source**

```dart
final models = FaceModels.custom((file) => myStorage.read(file));
final detector = await FaceDetector.create(models: models);
```

The function gets a file name from the table above and returns its bytes
(your own server with authentication, an expansion file, ...). The bytes
are used as returned: there is no SHA-256 check and no cache, `missing()`
is always empty and `download()` downloads nothing.

`initializeSegmentation(models: ...)` takes the same parameter and defaults to
the detector's.

### The `download_models` command

`dart run face_detection_tflite:download_models` puts model files into your app's assets, so the
app bundles them and needs no network for them. Run it in your app's root
folder (the one with `pubspec.yaml` and `lib/`). It is plain Dart: it runs on
your computer, never inside the app.

| Flag | What it does |
|------|--------------|
| (none) | The same as `--auto`. |
| `--auto` | Scans `lib/` for the face_detection_tflite API your code uses and bundles only the files that code needs. Prints every decision and the reason for it. |
| `--models <file>,<file>` | Bundles exactly these files (names from `--list`). Can be repeated. |
| `--all` | Bundles every model file. |
| `--list` | Prints every file with its size, what it is for, its SHA-256 and its hosts. Downloads nothing. |
| `--out <dir>` | Puts the files in `<dir>` instead of `assets/face_detection_tflite/models/`. `<dir>` must be inside the app. Load the files with `FaceModels.bundled(directory: '<dir>')`. |
| `--host <url>` | Downloads from this host instead of the default hosts. Repeat it for more hosts; they are tried in order. A default host's URL keeps its meaning (see [`hosts`](#hosts)). |
| `--force` | Downloads again even when a verified copy is already there. |
| `--no-pubspec` | Leaves `pubspec.yaml` alone and prints the lines to add. |
| `-h`, `--help` | Prints the help. |

Pass only one of `--auto`, `--models` and `--all`.

**How `--auto` decides.** The command reads every `.dart` file under `lib/`.
Comments and the text inside strings do not count. It is a text scan, not a
compiler, and when it cannot tell which value an argument has, it bundles
every file that argument could need and says so:

1. If `FaceDetector` appears nowhere, it bundles nothing and exits with code 1.
2. For each call of it (`FaceDetector(...)`, `FaceDetector.create(...)`,
   `FaceDetector.modelFilesFor(...)`, ...), it reads the named arguments in the
   table below. A missing argument means its default. A constant (`true`,
   `false`, `EnumType.value` or `.value`) bundles that value's files. Any
   other expression (a variable, a condition) bundles the files of every
   value. If the class is only mentioned and never called, the defaults are
   used once.
3. The names in the last rows add their files wherever they appear outside
   those arguments (for example a model passed through a variable).

| Code in your `lib/` | Files it bundles |
|---|---|
| Any use of `FaceDetector` | `face_landmark.tflite`, `iris_landmark.tflite`, `face_blendshapes.tflite` |
| `model: FaceDetectionModel.frontCamera` | `face_detection_front.tflite` |
| `model: FaceDetectionModel.backCamera` (also when the argument is left out) | `face_detection_back.tflite` |
| `model: FaceDetectionModel.shortRange` | `face_detection_short_range.tflite` |
| `model: FaceDetectionModel.full` | `face_detection_full_range.tflite` |
| `model: FaceDetectionModel.fullSparse` | `face_detection_full_range_sparse.tflite` |
| `FaceDetectionModel.frontCamera` anywhere else in `lib/` | `face_detection_front.tflite` |
| `FaceDetectionModel.backCamera` anywhere else in `lib/` | `face_detection_back.tflite` |
| `FaceDetectionModel.shortRange` anywhere else in `lib/` | `face_detection_short_range.tflite` |
| `FaceDetectionModel.full` anywhere else in `lib/` | `face_detection_full_range.tflite` |
| `FaceDetectionModel.fullSparse` anywhere else in `lib/` | `face_detection_full_range_sparse.tflite` |
| `FaceDetectionModel.values` anywhere else in `lib/` | `face_detection_front.tflite`, `face_detection_back.tflite`, `face_detection_short_range.tflite`, `face_detection_full_range.tflite`, `face_detection_full_range_sparse.tflite` |
| `withSegmentation` anywhere else in `lib/` | `selfie_segmenter.tflite` |
| `initializeSegmentation` anywhere else in `lib/` | `selfie_segmenter.tflite` |
| `SegmentationWorker` anywhere else in `lib/` | `selfie_segmenter.tflite` |
| `SelfieSegmentation` anywhere else in `lib/` | `selfie_segmenter.tflite` |
| `SegmentationModel.general` anywhere else in `lib/` | `selfie_segmenter.tflite` |
| `SegmentationModel.landscape` anywhere else in `lib/` | `selfie_segmenter_landscape.tflite` |
| `SegmentationModel.multiclass` anywhere else in `lib/` | `selfie_multiclass.tflite` |
| `SegmentationModel.values` anywhere else in `lib/` | `selfie_segmenter.tflite`, `selfie_segmenter_landscape.tflite`, `selfie_multiclass.tflite` |
| `getFaceEmbedding` anywhere else in `lib/` | `intel0095_float32.tflite` |
| `getFaceEmbeddings` anywhere else in `lib/` | `intel0095_float32.tflite` |
| `getFaceEmbeddingFromFilepath` anywhere else in `lib/` | `intel0095_float32.tflite` |
| `getFaceEmbeddingFromMat` anywhere else in `lib/` | `intel0095_float32.tflite` |
| `getFaceEmbeddingFromMatBytes` anywhere else in `lib/` | `intel0095_float32.tflite` |
| `FaceEmbedding` anywhere else in `lib/` | `intel0095_float32.tflite` |

The scanner does not read `mode:`, so any use of `FaceDetector` bundles the
mesh, iris and blendshape models, which `FaceDetectionMode.fast` never
loads. An app that only uses `fast` can bundle just its detection model
with `--models face_detection_back.tflite` (or the model it uses).

After downloading, `--auto` names the files in the package's folder (or the
`--out` folder) that your code no longer needs, so you can delete them to make
the app smaller. It never deletes anything itself. To bundle less than
`--auto` chooses, use `--models`.

**Checks and retries.** Every download is checked against its SHA-256. A file
that is already in the folder with the right SHA-256 is skipped (`--force`
downloads it again); a file with a wrong SHA-256 is downloaded again. Each
host gets 3 attempts, with waits of 1 s and then 2 s, for network errors,
timeouts (30 s), HTTP 408, 429 and 5xx, and wrong bytes. Any other HTTP status
(for example 403 or 404) moves to the next host at once. The command has no
flags for the attempts or the timeout.

**Exit codes.** `0` when every file is ready; `1` when a file failed, when
there is no `lib/` folder, or when `--auto` found no use; `64` for invalid
arguments (an unknown flag or file name, more than one of `--auto`, `--models`
and `--all`, or an `--out` that names the app's root folder).

**`pubspec.yaml`.** The command adds each folder it wrote to under
`flutter:` `assets:`, unless it is already listed:

```yaml
flutter:
  assets:
    - assets/face_detection_tflite/models/
```

Flutter does not include subfolders of a listed folder, so the folder itself
must be listed. Rebuild the app after running the command: a hot reload does
not add assets. If `--out` names a folder outside the current folder, the
command prints a note and does not edit `pubspec.yaml`.

### Runtime download options

`FaceModels.download()` and `FaceModels.bundledThenDownload()` take the same options.
Every one is optional:

```dart
final models = FaceModels.download(
  hosts: ['https://models.example.com/face_detection_tflite', ...FaceModels.defaultHosts],
  allowedModels: {'intel0095_float32.tflite'},
  cacheDirectory: '/path/to/a/folder/of/its/own',
  attemptsPerHost: 3,
  timeout: const Duration(seconds: 30),
  fetcher: ModelFetcher.platform(),
);
```

| Option | Default | What it does |
|--------|---------|--------------|
| `hosts` | `FaceModels.defaultHosts` | The hosts to download from, in order. Replaces the default hosts. |
| `allowedModels` | every file | The only files this provider ever downloads. Any other file fails with reason `notAllowed`, without touching the network. A name that is not a file of the package throws `ArgumentError` at once. |
| `cacheDirectory` | the app's data folder | Where downloaded files are stored (see [Where downloads are stored](#where-downloads-are-stored)). Ignored on the web. |
| `attemptsPerHost` | `3` | Attempts at each host before the next one. Must be at least 1. |
| `timeout` | 30 seconds | How long to wait for a host to answer, and for the next part of a file once it is arriving. Must be more than zero. |
| `fetcher` | `ModelFetcher.platform(timeout: timeout)` | Performs every HTTP GET. Replaces the `httpClient` option of earlier versions. |
| `headerTimeout` | `timeout` | How long to wait for a host's response headers. Must be more than zero. |
| `onCacheWriteFailed` | a line in the app's log | Web only: called with a file the browser refused to store (quota). The file is then kept in memory for this page only. |
| `directory`, `bundle` | each file's asset folder, `rootBundle` | `bundledThenDownload` only: where the bundled files are, as in `FaceModels.bundled()`. |

A bad `attemptsPerHost` or `timeout` throws `ArgumentError` when the provider
is created.

#### hosts

A host is a base URL: the file name is added to it, so
`https://models.example.com/face_detection_tflite` serves
`https://models.example.com/face_detection_tflite/intel0095_float32.tflite`. Your own host can carry any
subset of the files: every file is checked against its SHA-256, whichever host
served it. Spread `FaceModels.defaultHosts` after your own to keep the defaults as
fallbacks.

The default hosts are the package's GitHub release and its Hugging Face mirror.
On the web, GitHub release downloads send no CORS headers, so the web default is
the same files on `raw.githubusercontent.com` at the release tag:

| Platform | `defaultHosts`, in order |
|---|---|
| Android, iOS, macOS, Windows, Linux | `https://github.com/hugocornellier/face_detection_tflite/releases/download/models-v2`<br>`https://huggingface.co/hugocornellier/face_detection_tflite-models/resolve/96674022f2dc9166b940e19d17408c50b320bb6a` |
| Web | `https://raw.githubusercontent.com/hugocornellier/face_detection_tflite/models-v2/assets/models`<br>`https://huggingface.co/hugocornellier/face_detection_tflite-models/resolve/96674022f2dc9166b940e19d17408c50b320bb6a` |

Every file is on both hosts.

A default host's URL in `hosts` stands for its kind (GitHub or Hugging Face),
not for that exact URL: for each file it means that file's own host of that
kind, and on the web the GitHub release URL means the `raw.githubusercontent.com`
one. A file the kind does not carry skips it. Trailing slashes
are ignored and the same URL is tried only once. With `hosts: []` nothing is
downloaded and every file fails with reason `notFound`.

#### Retries

Each host gets `attemptsPerHost` attempts (by default 3, with waits of 1 s and
then 2 s) for network errors, timeouts, HTTP 408, 429 and 5xx, and wrong bytes
(a SHA-256 that does not match, including a file cut short). Any other HTTP
status (for example 403 or 404) moves to the next host at once. When every
host has failed, loading throws a `FaceModelException` (see [Errors](#errors)).

#### fetcher

On Android, iOS, macOS, Windows and Linux, downloads use `dart:io`'s
`HttpClient`, which follows redirects and uses the `http_proxy`,
`https_proxy` and `no_proxy` environment variables but not the system's proxy
settings. On the web they use the browser's `fetch`. To use your own HTTP stack
(a proxy, authentication headers, a test double), pass a `fetcher:`, a
`ModelFetcher` whose `get(uri)` returns a `ModelFetchResponse` (the status
code, the content length if known, and the body as a byte stream):

```dart
class MyFetcher extends ModelFetcher {
  @override
  Future<ModelFetchResponse> get(Uri uri) async {
    final response = await myHttp.get(uri); // your client
    return ModelFetchResponse(
      statusCode: response.statusCode,
      contentLength: response.contentLength,
      body: response.byteStream,
    );
  }
}

final models = FaceModels.download(fetcher: MyFetcher());
```

`get` must follow redirects itself and return every status code as it is. It
throws only when there is no answer at all (no network, a DNS or TLS error, a
refused connection). The provider does the retries, the timeout and the
SHA-256 check. To add something to the default fetcher, wrap it:

```dart
class LoggingFetcher extends ModelFetcher {
  final ModelFetcher _inner = ModelFetcher.platform();

  @override
  Future<ModelFetchResponse> get(Uri uri) {
    print('GET $uri');
    return _inner.get(uri);
  }
}
```

### Checking, downloading and removing files

```dart
final models = FaceModels.download();
final files = FaceDetector.modelFilesFor(withEmbedding: true);

final missing = await models.missing(files); // never uses the network
if (missing.isNotEmpty) {
  await models.download(files, onProgress: (p) {
    print('${p.file} (${p.fileIndex + 1} of ${p.fileCount}): '
        '${(p.fraction * 100).round()}% of all files');
  });
}
final detector = await FaceDetector.create(models: models);

final cached = await models.isAvailable('intel0095_float32.tflite');
await models.remove('intel0095_float32.tflite'); // one cached file
await models.clearCache(); // this package's own cached model files only
```

| Member | What it does |
|--------|--------------|
| `FaceDetector.modelFilesFor(...)` | The files a detector configuration needs. Takes the same configuration arguments as the detector. |
| `models.missing(files)` | The files among `files` that are neither bundled nor cached, so loading them would download them (or fail, with `FaceModels.bundled()`). Never uses the network. Always empty for `FaceModels.custom()`. |
| `models.download(files, onProgress: ...)` | Downloads and caches the missing files, without loading them into a detector. Every file is checked first: with `FaceModels.bundled()` a missing file fails with `notBundled`, and a file not in `allowedModels` fails with `notAllowed`, before anything is downloaded. |
| `models.isAvailable(file)` | Whether `file` can be loaded without the network: bundled, or cached with the right SHA-256 (a cached copy with a wrong SHA-256 is deleted). Always true for `FaceModels.custom()`. |
| `models.remove(file)` | Deletes the cached copy of `file`. Does nothing for `FaceModels.bundled()` and `FaceModels.custom()`; bundled files are never removed. |
| `models.clearCache()` | Deletes the cached copies of this package's own model files, and partial downloads of them. Nothing else is ever deleted (another file in a `cacheDirectory:` folder stays). Does nothing for `FaceModels.bundled()` and `FaceModels.custom()`. |
| `models.load(file)` | The bytes of `file`, from wherever this provider gets them. Detectors call it; you rarely need to. |
| `FaceModels.files` | Every model file of the package (`ModelFile`: `name`, `sizeBytes`, `sha256`, `description`, ...). |
| `FaceModels.defaultHosts` | The default hosts for the current platform (see [hosts](#hosts)). |

Every method throws `ArgumentError` for a name that is not a file of the
package.

`onProgress` receives a `ModelDownloadProgress` while each file arrives:

| Field | Meaning |
|-------|---------|
| `file` | The file being downloaded. |
| `fileIndex` | Its position among the files being downloaded, from 0. |
| `fileCount` | How many files are being downloaded (files already available are not counted). |
| `fileBytes`, `fileTotal` | Bytes of this file received so far, and its size. |
| `bytes`, `totalBytes` | Bytes of all files received so far, and their total size. |
| `fraction` | `bytes / totalBytes`, from 0.0 to 1.0, over all files. |

The last event always has a `fraction` of 1.0 when the download succeeds. When
nothing is missing there is a single event, with `fileCount` 0 and a `fraction`
of 1.0.

### Where downloads are stored

Downloaded files are stored in `<app folder>/<package>/<release tag>/`, here
`<app folder>/face_detection_tflite/models-v2/`, where the app folder is:

| Platform | App folder |
|----------|------------|
| Android | The app's `files` folder (`/data/user/<user>/<application id>/files`), the folder `path_provider`'s `getApplicationSupportDirectory()` returns. |
| iOS | `Library/Application Support` in the app's container, as `getApplicationSupportDirectory()`. |
| macOS | `~/Library/Application Support/<bundle id>` (inside the app's container when it is sandboxed), as `getApplicationSupportDirectory()`. |
| Windows | `%LOCALAPPDATA%\<executable name>` |
| Linux | `$XDG_DATA_HOME/<executable name>`, or `~/.local/share/<executable name>` when `XDG_DATA_HOME` is not set to an absolute path. |
| Web | No folder: the browser's Cache Storage, in a cache named `face_detection_tflite-models-v2`. |

- `cacheDirectory:` wins over all of these on native platforms: every
  downloaded file then goes straight into that folder, with no subfolders.
  It can be any folder of the app: `clearCache()` deletes only this package's
  own model files there (and partial downloads of them), never another file.
- On Android, if the app's folder cannot be found, files go to a folder under
  the temporary folder, and the app's log says so once.
- On the web, if Cache Storage is not available (an insecure origin, some
  private modes) or is full, files are kept in memory until the page is closed.
- If the folder cannot be found or written (for example `LOCALAPPDATA` or
  `HOME` is not set), loading fails with reason `cacheWriteFailed`; pass a
  writable `cacheDirectory:`.
- A file is written to a temporary name and then renamed, so a crash never
  leaves half a file. A cached file is checked against its SHA-256 each time it
  is read; a bad copy is deleted and downloaded again.
- Bundled files are never copied into the cache.

### Errors

Every model loading failure is a `FaceModelException` (a subclass of
`ModelException`) with:

- `file`: the file that could not be loaded;
- `reason`: a `ModelErrorReason` (table below);
- `attempts`: every attempt in order (the bundle check, the `allowedModels`
  check, then each download), each a `ModelAttempt` with `host` (`GitHub`,
  `Hugging Face`, a host name, `bundle` or `cache`), `uri`, `reason`,
  `statusCode` and `detail`;
- `message`: a first line that sums up every attempt (for example
  `GitHub 3x offline; Hugging Face 3x offline`), then what to do.

```dart
try {
  final detector = await FaceDetector.create(models: FaceModels.download());
} on FaceModelException catch (e) {
  print('${e.file}: ${e.reason}');
  for (final attempt in e.attempts) {
    print(attempt); // host (url): what went wrong
  }
  print(e.message);
}
```

`FaceModelException` extends `ModelException`, which this package also exports.
`ModelException`, `ModelErrorReason`, `ModelFile` and the other shared names
come from flutter_litert's [model loading](https://pub.dev/packages/flutter_litert#model-loading-types-for-packages), so every detection
package built on it (flutter_litert 4.5.0 or later) exports the same types,
and an app that imports two of them needs no import prefix for these names.

| `reason` | When | What to do |
|----------|------|------------|
| `notBundled` | `FaceModels.bundled()` and the file is not in the app's assets. | Run the command the message gives (`dart run face_detection_tflite:download_models --models <file>`), check that `pubspec.yaml` lists the folder, and rebuild the app. Or download the file at run time (C or D). |
| `notAllowed` | The file is not in `allowedModels`. Nothing was downloaded. | Add it to `allowedModels`, bundle it, or use a configuration that does not need it. |
| `offline` | No host could be reached at all. | Check that the device is online. Android release builds need the `INTERNET` permission and sandboxed macOS apps the `network.client` entitlement (see [Platform notes](#platform-notes-for-runtime-downloads)). On the web, check that every host sends CORS headers. |
| `timeout` | No host answered in time, or a download stalled for longer than `timeout` (some hosts may have been unreachable). | Check the connection, or pass a longer `timeout:`. |
| `notFound` | Every host answered 404 (or `hosts` had none that carries the file). | Check that each of your hosts serves `<host>/<file>`, or spread `FaceModels.defaultHosts` into `hosts`. |
| `httpError` | The hosts answered with other errors (such as 403 or 503, or a mix of errors). | Try again later; `attempts` shows each answer. |
| `checksumMismatch` | A host sent bytes that do not match the SHA-256 (a wrong or stale mirror, a captive portal, a file cut short). | Check your own hosts' files; on a public network, sign in to it first. |
| `cacheWriteFailed` | The file was downloaded and verified but could not be stored. | Free some storage, or pass a writable `cacheDirectory:`. |

Other errors:

| Exception | When |
|-----------|------|
| `ArgumentError` | A name that is not a file of the package (in `allowedModels`, `load`, `missing`, `download`, `isAvailable` or `remove`), or `attemptsPerHost` below 1 or a `timeout` that is not positive. |
| `StateError` | A detection call before `initialize()` (or `create()`), `initialize()` called twice without `dispose()`, or a segmentation call before `initializeSegmentation()` (or `withSegmentation: true`). |

### Platform notes for runtime downloads

These apply to C and D only; bundled models need nothing.

- **Android:** release builds need
  `<uses-permission android:name="android.permission.INTERNET"/>` in
  `android/app/src/main/AndroidManifest.xml` (debug builds have it already).
- **macOS:** a sandboxed app needs
  `<key>com.apple.security.network.client</key><true/>` in both
  `macos/Runner/DebugProfile.entitlements` and `macos/Runner/Release.entitlements`.
- **iOS, Linux, Windows:** nothing to add.
- **Web:** hosts must send CORS headers. The web default hosts
  (`raw.githubusercontent.com` and Hugging Face) do; GitHub release downloads
  (`github.com/.../releases/download/...`) do not, so a GitHub release URL in
  `hosts` is turned into its `raw.githubusercontent.com` form for the package's
  own files. Downloads are cached in the browser's Cache Storage.

Without network access a download fails with reason `offline` (or `timeout`).
Bundle the models (A or B) for apps that must work offline.

### No extra dependencies

Model loading is flutter_litert's [model loading](https://pub.dev/packages/flutter_litert#model-loading-types-for-packages), which this package
already depends on. On Android, iOS, macOS, Linux and Windows a download
streams to disk (a large file is never held whole in memory) and a cut
download resumes where it stopped, also after an app restart; its docs cover
this and `loadFile` and `importFile`.

Model loading adds no packages to your app: no `http`, no `crypto` and no
`path_provider`. The SHA-256 check is built in, downloads use `dart:io`'s
`HttpClient` (the browser's `fetch` on the web), and the cache folder is found
without a plugin. `download_models` is plain Dart and runs with the Flutter SDK
alone.

## Models

All TFLite models are sourced from Google's [MediaPipe](https://mediapipe.dev/) framework. The one exception is the face embedding model `intel0095_float32.tflite`, Intel's OpenVINO `face-reidentification-retail-0095` (Apache 2.0, see [Model sources and licences](#model-sources-and-licences)). Where available, official model cards are archived in [`doc/model_cards/`](doc/model_cards/):

| Model | File | Model Card |
|-------|------|------------|
| Face Detection (front camera / short range) | `face_detection_front.tflite`, `face_detection_short_range.tflite` | [blazeface_short_range_model_card.pdf](doc/model_cards/blazeface_short_range_model_card.pdf) · [mediapipe.page.link/blazeface-mc](https://mediapipe.page.link/blazeface-mc) |
| Face Detection (back camera / full range) | `face_detection_back.tflite`, `face_detection_full_range.tflite` | [blazeface_full_range_model_card.pdf](doc/model_cards/blazeface_full_range_model_card.pdf) · [mediapipe.page.link/blazeface-back-mc](https://mediapipe.page.link/blazeface-back-mc) |
| Face Detection (full range sparse) | `face_detection_full_range_sparse.tflite` | [blazeface_full_range_sparse_model_card.pdf](doc/model_cards/blazeface_full_range_sparse_model_card.pdf) · [mediapipe.page.link/blazeface-back-sparse-mc](https://mediapipe.page.link/blazeface-back-sparse-mc) |
| Face Mesh (468-point landmark) | `face_landmark.tflite` | [face_landmark_model_card.pdf](doc/model_cards/face_landmark_model_card.pdf) · [mediapipe.page.link/facemesh-mc](https://mediapipe.page.link/facemesh-mc) |
| Iris Landmark (76-point) | `iris_landmark.tflite` | [iris_landmark_model_card.pdf](doc/model_cards/iris_landmark_model_card.pdf) · [mediapipe.page.link/iris-mc](https://mediapipe.page.link/iris-mc) |
| Face Blendshapes (52-coefficient) | `face_blendshapes.tflite` | [blendshape_v2_model_card.pdf](doc/model_cards/blendshape_v2_model_card.pdf) · [official PDF](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Blendshape%20V2.pdf) |
| Selfie Segmentation | `selfie_segmenter.tflite`, `selfie_segmenter_landscape.tflite` | [selfie_segmentation_model_card.pdf](doc/model_cards/selfie_segmentation_model_card.pdf) · [mediapipe.page.link/selfiesegmentation-mc](https://mediapipe.page.link/selfiesegmentation-mc) |
| Multiclass Segmentation | `selfie_multiclass.tflite` | [multiclass_segmentation_model_card.pdf](doc/model_cards/multiclass_segmentation_model_card.pdf) |
| Face Embedding (256-dim) | `intel0095_float32.tflite` | [Intel model card](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/face-reidentification-retail-0095/README.md) · [About the face embedding model](#about-the-face-embedding-model) |

`face_blendshapes.tflite` (955,312 bytes, SHA-256 `4f36dded049db18d76048567439b2a7f58f1daabc00d78bfe8f3ad396a2d2082`) is extracted from Google's official `face_landmarker.task` float16 v1 bundle.

## Model sources and licences

The Dart code in this package is Apache 2.0 (see [`LICENSE`](LICENSE)). The model files are separate works with their own licences, listed here file by file. Every detection, mesh, iris, blendshape and segmentation file is a Google MediaPipe model under Apache 2.0. The face embedding model, `intel0095_float32.tflite`, is Intel's Apache 2.0 `face-reidentification-retail-0095`; read the note on its training data below the table.

| File | What it does | Original source (exact version) | Maker | Code licence | Weights licence | Training data and its terms | Commercial use | Our modifications | SHA-256 (first 16) |
|---|---|---|---|---|---|---|---|---|---|
| `face_detection_front.tflite` | Face detector, front camera / short range (BlazeFace) | https://storage.googleapis.com/mediapipe-assets/face_detection_short_range.tflite | Google LLC (MediaPipe) | Apache-2.0 | Apache-2.0 ([model card](https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Model%20Card%20(Short%20Range).pdf)) | Described in Google's model card | Yes (Apache-2.0 conditions) | None (same bytes as `face_detection_short_range.tflite`) | `3bc182eb9f33925d` |
| `face_detection_short_range.tflite` | Face detector, short range (BlazeFace) | https://storage.googleapis.com/mediapipe-assets/face_detection_short_range.tflite | Google LLC (MediaPipe) | Apache-2.0 | Apache-2.0 (same card) | Described in Google's model card | Yes (Apache-2.0 conditions) | None | `3bc182eb9f33925d` |
| `face_detection_back.tflite` | Face detector, back camera (BlazeFace) | https://github.com/google-ai-edge/mediapipe/blob/b133b0f200/mediapipe/models/face_detection_back.tflite (commit b133b0f200) | Google LLC (MediaPipe) | Apache-2.0 | Apache-2.0 (MediaPipe repository) | Described in Google's model card | Yes (Apache-2.0 conditions) | None | `e376cf6b168d5ece` |
| `face_detection_full_range.tflite` | Face detector, full range (BlazeFace) | https://storage.googleapis.com/mediapipe-assets/modules/face_detection/face_detection_full_range.tflite | Google LLC (MediaPipe) | Apache-2.0 | Apache-2.0 ([model card](https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Model%20Card%20(Full%20Range).pdf)) | Described in Google's model card | Yes (Apache-2.0 conditions) | None | `99bf9494d84f50ac` |
| `face_detection_full_range_sparse.tflite` | Face detector, full range, sparse (BlazeFace) | https://storage.googleapis.com/mediapipe-assets/modules/face_detection/face_detection_full_range_sparse.tflite | Google LLC (MediaPipe) | Apache-2.0 | Apache-2.0 ([model card](https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Sparse%20Model%20Card%20(Full%20Range).pdf)) | Described in Google's model card | Yes (Apache-2.0 conditions) | None | `671dd2f9ed11a784` |
| `face_landmark.tflite` | 468-point face mesh | https://storage.googleapis.com/mediapipe-assets/models/face_landmark.tflite | Google LLC (MediaPipe) | Apache-2.0 | Apache-2.0 ([Face Mesh V2 card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf)) | Described in Google's model card | Yes (Apache-2.0 conditions) | None | `2efcb4f4de43c761` |
| `iris_landmark.tflite` | Iris landmarks | https://storage.googleapis.com/mediapipe-assets/iris_landmark.tflite | Google LLC (MediaPipe) | Apache-2.0 | Apache-2.0 (Iris model card, archived in [`doc/model_cards/`](doc/model_cards/)) | Described in Google's model card | Yes (Apache-2.0 conditions) | None | `d1744d2a09c25f50` |
| `face_blendshapes.tflite` | 52 blendshape coefficients | Member `face_blendshapes.tflite` of https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task (float16, version 1) | Google LLC (MediaPipe) | Apache-2.0 | Apache-2.0 ([Blendshape V2 card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Blendshape%20V2.pdf)) | Described in Google's model card | Yes (Apache-2.0 conditions) | Extracted from the `.task` zip as stored; bytes unchanged | `4f36dded049db18d` |
| `selfie_segmenter.tflite` | Person/background segmentation, 256x256 | https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite (float16, version 1) | Google LLC (MediaPipe) | Apache-2.0 | Apache-2.0 ([Selfie Segmentation card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Selfie%20Segmentation.pdf)) | Described in Google's model card | Yes (Apache-2.0 conditions) | None | `191ac9529ae506ee` |
| `selfie_segmenter_landscape.tflite` | Person/background segmentation, 144x256 | https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter_landscape/float16/1/selfie_segmenter_landscape.tflite (float16, version 1) | Google LLC (MediaPipe) | Apache-2.0 | Apache-2.0 (same card) | Described in Google's model card | Yes (Apache-2.0 conditions) | None | `490e9ea734313e0d` |
| `selfie_multiclass.tflite` | Multiclass segmentation | https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite (float32, version 1) | Google LLC (MediaPipe) | Apache-2.0 | Apache-2.0 ([Multiclass Segmentation card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Multiclass%20Segmentation.pdf)) | Described in Google's model card | Yes (Apache-2.0 conditions) | Renamed only | `c6748b1253a99067` |
| `intel0095_float32.tflite` | 256-dimension face embedding (face recognition) | Intel OpenVINO Open Model Zoo [`face-reidentification-retail-0095`](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/face-reidentification-retail-0095/README.md) (model files of OMZ release 2023.0), converted from Intel's PyTorch training checkpoint [`Mobilenet_se_focal_121000.pt`](https://download.01.org/openvinotoolkit/open_model_zoo/training_toolbox_pytorch/models/fr/Mobilenet_se_focal_121000.pt) | Intel Corporation | Apache-2.0 ([open_model_zoo](https://github.com/openvinotoolkit/open_model_zoo/blob/master/LICENSE); training code [face_recognition.pytorch](https://github.com/grib0ed0v/face_recognition.pytorch), Apache-2.0) | Apache-2.0 (the model's `model.yml` names the open_model_zoo licence) | Not named by Intel. Most likely VGGFace2: the checkpoint's classifier has 9,131 classes, VGGFace2's identity count, and Intel's training toolbox trains on VGGFace2. VGGFace2's 2019 page: "available to download for commercial/research purposes under a Creative Commons Attribution-ShareAlike 4.0 International License. The copyright remains with the original owners of the image." Oxford has since withdrawn the dataset. | Yes under the Apache-2.0 weights licence; see the training-data note below | Converted by this package to float32 TFLite (no quantisation), input changed to RGB in [-1, 1] (see below) | `0dd1addf3b165e61` |

### About the face embedding model

- The face embedding model is `intel0095_float32.tflite`, Intel's
  [`face-reidentification-retail-0095`](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/intel/face-reidentification-retail-0095/README.md)
  from the OpenVINO Open Model Zoo (model files of release 2023.0), made by
  Intel Corporation. It is a MobileNet V2 style network with squeeze-excitation
  blocks and PReLU, 128x128 input, 256-value output.
- Code licence Apache-2.0 (open_model_zoo, and the training code
  face_recognition.pytorch). Weights licence Apache-2.0: the model's
  `model.yml` gives `license:
  https://raw.githubusercontent.com/openvinotoolkit/open_model_zoo/master/LICENSE`,
  the Apache License 2.0.
- Training data: Intel's model card does not name it. It is most likely
  VGGFace2: the checkpoint's classifier head has exactly 9,131 classes, the
  identity count of VGGFace2, and Intel's training toolbox README trains on
  VGGFace2. VGGFace2's page in 2019 said: "available to download for
  commercial/research purposes under a Creative Commons Attribution-ShareAlike
  4.0 International License. The copyright remains with the original owners of
  the image." Oxford has since withdrawn the dataset and today's page shows no
  licence. Commercial use: allowed by the Apache-2.0 weights licence. Whether
  the ShareAlike terms or the image copyright reach trained weights is a legal
  question this package cannot answer for you; check it for your use.
- Our modifications: converted from Intel's PyTorch checkpoint
  `Mobilenet_se_focal_121000.pt` (the training toolbox's published weights).
  A wrapper maps the package's input (RGB in [-1, 1], NHWC) to the RGB/255 the
  checkpoint expects; it was exported to ONNX (PyTorch 2.15.0, opset 17,
  onnxsim 0.6.5) and converted with onnx2tf 2.6.9 and TensorFlow 2.22.0 to a
  float32 TFLite file (no quantisation, builtin ops only). Its output matches
  Intel's OpenVINO IR (release 2023.0, FP32) to cosine similarity 0.99994 or
  better on LFW face crops.
- It replaces `mobilefacenet.tflite` (the sirius-ai/MobileFaceNet_TF checkpoint
  trained on InsightFace MS1M-V2, non-commercial research use only). Version
  7.0.0 and later do not use that file. Versions 4.3.0 to 6.10.2 contain and
  use it, and it is still attached to the older GitHub releases
  [`models`](https://github.com/hugocornellier/face_detection_tflite/releases/tag/models)
  and [`models-v1`](https://github.com/hugocornellier/face_detection_tflite/releases/tag/models-v1):
  treat it there as non-commercial research use only. Embeddings from the old
  and new model are not comparable: re-enrol stored faces.
- **Not loaded unless you use it.** The embedding model is never downloaded,
  bundled or loaded unless your app calls an embedding method
  (`getFaceEmbedding`, `getFaceEmbeddings`, `getFaceEmbeddingFromMat`,
  `getFaceEmbeddingFromMatBytes`). Detection, mesh, iris, blendshapes and
  segmentation do not need it. `dart run face_detection_tflite:download_models`
  with no flags bundles it only if your code calls one of those methods;
  `--all` includes it. Embedding methods are not available on web, so web apps
  never fetch it.
- **It is a biometric model.** Face embeddings identify people. Apps that use
  them have data-protection duties (for example GDPR and BIPA-type laws)
  whatever the model licence says. Google's face model cards also state: "Any
  form of surveillance or identity recognition is explicitly out of scope and
  not enabled by this technology." That sentence is about Google's models; the
  embedding model is not one of them.

### What your app must do

- **Apache-2.0 files (every file above):** give your users a copy of the Apache License 2.0 and keep the attribution to Google LLC / MediaPipe and Intel Corporation. Reproducing this package's [`NOTICE`](NOTICE) in your app's licences screen does both. Flutter's built-in licence page collects each package's `LICENSE` file but not a file named `NOTICE`, so this package adds the `NOTICE` text to `LicenseRegistry` itself (under "face_detection_tflite models") the first time it loads a model; `showLicensePage` shows it.
- **`intel0095_float32.tflite`:** it is a biometric model; see the note above.
- If you modify a model file and redistribute it, Apache-2.0 section 4(b) requires a prominent notice that you changed it.

### Where the files are hosted

This package ships no model files on pub.dev. Each file is published unchanged as an asset of the [`models-v2` GitHub release](https://github.com/hugocornellier/face_detection_tflite/releases/tag/models-v2) (with `LICENSE` and `NOTICE`), and mirrored on Hugging Face at [hugocornellier/face_detection_tflite-models](https://huggingface.co/hugocornellier/face_detection_tflite-models), pinned to commit `96674022f2dc9166b940e19d17408c50b320bb6a`. On the web the GitHub files are fetched from `raw.githubusercontent.com` at the `models-v2` tag, because GitHub release downloads send no CORS headers. Whichever host a file comes from, the downloader and `dart run face_detection_tflite:download_models` check it against the SHA-256 in this package's built-in table.

### Only the models you use

An app gets only the models its code uses. `dart run face_detection_tflite:download_models` with no flags scans your `lib/` code and bundles only those files. At runtime, `initialize()` loads only what your configuration needs, and optional features (blendshapes, segmentation, embeddings) load on first use of their API.

## Bounding Boxes

<img src="assets/screenshots/group-shot-bounding-box-ex1.png" width="600" alt="Bounding Boxes">

The boundingBox property returns a BoundingBox object representing the face bounding box in
absolute pixel coordinates. The BoundingBox provides convenient access to corner points,
dimensions (width and height), and the center point.

### Accessing Corners

```dart
final BoundingBox boundingBox = face.boundingBox;

// Access individual corners by name (each is a Point with x and y)
final Point topLeft     = boundingBox.topLeft;       // Top-left corner
final Point topRight    = boundingBox.topRight;      // Top-right corner
final Point bottomRight = boundingBox.bottomRight;   // Bottom-right corner
final Point bottomLeft  = boundingBox.bottomLeft;    // Bottom-left corner

// Access coordinates
print('Top-left: (${topLeft.x}, ${topLeft.y})');
```

### Additional Bounding Box Parameters

```dart
final BoundingBox boundingBox = face.boundingBox;

// Access dimensions and center
final double width  = boundingBox.width;     // Width in pixels
final double height = boundingBox.height;    // Height in pixels
final Point center = boundingBox.center;  // Center point

// Access coordinates
print('Size: ${width} x ${height}');
print('Center: (${center.x}, ${center.y})');

// Access all corners as a list (order: top-left, top-right, bottom-right, bottom-left)
final List<Point> allCorners = boundingBox.corners;
```

## Detection Score

Each detected face carries a confidence score: how sure the detector is that the
box actually contains a face.

```dart
final double score = face.score;

print('Confidence: ${(score * 100).toStringAsFixed(1)}%');
```

Key things to know:

- **Range is 0.0 to 1.0**, where higher means more confident.
- **In practice you only ever see scores of 0.5 or higher.** Anything below 0.5
  is filtered out internally and never returned, so 0.5 is effectively the floor.
- It reflects only "is this a face", not the quality of the landmarks, mesh, or
  any recognition/matching result.
- It is not a calibrated probability. Treat it as a relative confidence value,
  useful for ranking faces or applying your own stricter cutoff (for example,
  keeping only faces above 0.9).

```dart
// Example: keep only high-confidence faces
final strongFaces = faces.where((f) => f.score >= 0.9).toList();
```

### Mesh Score

When a face mesh is computed (standard or full mode), the mesh model reports its
own separate confidence that the aligned crop really is a face. Read it via
`face.meshScore` (a convenience proxy for `face.mesh?.score`):

```dart
final double? meshScore = face.meshScore;
if (meshScore != null) {
  print('Mesh confidence: ${(meshScore * 100).toStringAsFixed(1)}%');
}
```

- **Range is 0.0 to 1.0**, higher means more confident.
- **Null in fast mode** (no mesh is computed) or if the model omits the output.
- It is distinct from `face.score`: `face.score` comes from the detector, while
  `meshScore` comes from the mesh model on the aligned crop. A low `meshScore`
  can flag a crop the mesh model was unsure about (for example a bad alignment).
- Like `face.score`, it reflects "is this a face", not lighting, blur, or pose,
  so it is not a face-quality metric.
- This is the signal behind the
  [`minFacePresenceConfidence`](#minfacepresenceconfidence) gate, which drops
  faces the mesh model does not confirm (MediaPipe's `min_face_presence_confidence`).

## Detection Gates (minScore, minFaceSize & minFacePresenceConfidence)

`FaceDetector.create()` accepts three optional gates that filter which faces
come back. They apply on every platform and through every detection entry point.

```dart
final detector = await FaceDetector.create(
  minScore: 0.9,                   // keep only faces with confidence >= 0.9
  minFaceSize: 0.15,               // keep only faces at least 15% of image width
  minFacePresenceConfidence: 0.5,  // keep only faces the mesh model confirms
);
```

`minScore` and `minFaceSize` default to `0.0` (no filtering).
`minFacePresenceConfidence` defaults to `0.5`, matching MediaPipe, so the
second-stage mesh check is on out of the box (see below).

### `minScore`

Drops faces whose `face.score` is below the threshold, in the range `0.0` to
`1.0`. The comparison is inclusive, so a face exactly at the threshold is kept.

Because the detector already discards everything below its internal confidence
floor of `0.5` (this matches MediaPipe's default `min_detection_confidence`), a
`minScore` at or below `0.5` has no effect: only values above `0.5` tighten the
results. It cannot surface faces below `0.5`, and there is no way to loosen the
floor from this API.

### `minFaceSize`

Drops faces whose width, as a fraction of the image width, is below the
threshold (range `0.0` to `1.0`, inclusive). That fraction is exposed on every
face as `face.widthFraction`:

```dart
final double frac = face.widthFraction; // face width / image width, always 0..1
```

`minFaceSize` is inspired by Google ML Kit's `setMinFaceSize` (same head-width /
image-width ratio) with two deliberate differences:

- **Default is `0.0` here, `0.1` in ML Kit.** Defaulting to no filtering means
  adding the option never silently changes existing results.
- **It is a strict post-detection filter, not a detection-time hint.** ML Kit
  documents `minFaceSize` as the "smallest desired face size" that trades speed
  for small-face recall. Here the detector always runs on the full frame and
  small faces are then removed, so `minFaceSize` never changes which faces the
  detector can find. Faces that fail a gate are dropped right after the
  detector stage and skip the per-face mesh, iris and blendshape work (see
  the Notes below). `widthFraction` is measured on the
  detector's bounding box (clipped to the image), which approximates but is
  not identical to ML Kit's head measurement.

### `minFacePresenceConfidence`

Drops faces whose mesh "face flag" (`face.meshScore`, see [Mesh Score](#mesh-score))
is below the threshold, in the range `0.0` to `1.0` (inclusive). This is
MediaPipe's `min_face_presence_confidence`, the standard **second-stage** check:
the BlazeFace detector proposes a box, then the face-landmark model runs on the
aligned crop and reports how confident it is that the crop is really a face.
Detections the landmark model does not confirm are rejected here. This is the
gate that suppresses common false positives such as a hand or palm, which can
clear the first-stage detector but score near zero on the mesh model.

```dart
// Default 0.5 (MediaPipe's value) is applied automatically. To tune it:
final detector = await FaceDetector.create(minFacePresenceConfidence: 0.7);

// To opt out entirely and keep every detected box:
final detector = await FaceDetector.create(minFacePresenceConfidence: 0.0);
```

Notes specific to this gate:

- **Default is `0.5`**, matching MediaPipe. Unlike the other two gates it is not
  `0.0`, so upgrading to a version that includes it can drop faces the mesh
  model does not confirm. Set it to `0.0` to restore the older "return every
  detected box" behavior.
- **Only applies in `standard` and `full` modes**, where a mesh (and therefore a
  presence score) is computed. In `fast` mode there is no mesh, so the gate has
  no effect and every detected box is returned.
- A face whose `meshScore` is `null` (fast mode, or a mesh model that omits the
  presence output) always passes: a missing score is treated as "cannot
  evaluate", never as a rejection.
- Recommended values from field testing: `0.5` is safe (no observed effect on
  real, well-lit, roughly frontal faces) and removes most hand/palm false
  positives; `0.7` is tighter still. Very steep head angles or poor lighting can
  legitimately lower a real face's `meshScore`, so raise the threshold with care.

### Notes

- Invalid values (NaN, or outside `[0.0, 1.0]`) throw `ArgumentError` from
  `create()` / `initialize()`.
- The gates are also a performance optimization on every platform: in
  `standard` and `full` modes, detections that fail `minScore` or
  `minFaceSize` are dropped before the per-face mesh, iris and blendshape
  stages, and faces that fail `minFacePresenceConfidence` are dropped right
  after the mesh stage, before iris and blendshape run, so their landmark cost
  is skipped. The detector itself still runs on the full frame.
- Native and web filter identically, including for faces near the image border
  (`widthFraction` uses the visible, image-clipped width on both).
- For ad-hoc or per-call filtering you can also use `face.score` /
  `face.widthFraction` directly, for example
  `faces.where((f) => f.widthFraction >= 0.15)`.

## Landmarks

<img src="assets/screenshots/landmark-ex1.png" width="600" alt="Facial Landmarks">

The landmarks property returns a FaceLandmarks object with 6 key facial feature points
in absolute pixel coordinates. These landmarks provide quick access to common facial
features with convenient named properties.

### Accessing Landmarks

```dart
final FaceLandmarks landmarks = face.landmarks;

// Access individual landmarks using named properties
final leftEye  = landmarks.leftEye;
final rightEye = landmarks.rightEye;
final noseTip  = landmarks.noseTip;
final mouth    = landmarks.mouth;
final leftEyeTragion  = landmarks.leftEyeTragion;
final rightEyeTragion = landmarks.rightEyeTragion;

// Access coordinates
print('Left eye: (${leftEye?.x}, ${leftEye?.y})');
print('Nose tip: (${noseTip?.x}, ${noseTip?.y})');

// Iterate through all landmarks
for (final point in landmarks.values) {
  print('Landmark: (${point.x}, ${point.y})');
}
```

## Head Pose (Euler Angles)

Each `Face` exposes the head orientation as pitch, yaw and roll in degrees. The
sign conventions match Google ML Kit, so code migrating from
`google_mlkit_face_detection` can read the same values:

| Getter | Axis | Positive direction |
|--------|------|--------------------|
| `headEulerAngleX` | pitch | face tilts up |
| `headEulerAngleY` | yaw | face turns toward the right side of the image |
| `headEulerAngleZ` | roll | counter-clockwise in-plane tilt |

```dart
final angles = face.headEulerAngles; // HeadEulerAngles? (null if unavailable)
if (angles != null) {
  print('pitch: ${angles.x}, yaw: ${angles.y}, roll: ${angles.z}');
}

// Or read each axis directly (each is a double?):
final double? pitch = face.headEulerAngleX;
final double? yaw   = face.headEulerAngleY;
final double? roll  = face.headEulerAngleZ;
```

Pitch and yaw are derived from the 468-point 3D mesh, so they require a
detection mode that computes the mesh (`standard` or `full`). In `fast` mode
there is no mesh, so only roll is estimated (from the eye keypoints) and
pitch/yaw are reported as `0`.

These angles are estimates from the mesh geometry, not a calibrated pose
solver. Roll is the most reliable; yaw is good; pitch is the noisiest axis
(it depends on the mesh's relative depth, which is approximate). This mirrors
the accuracy characteristics of ML Kit's own head-angle outputs, and is
suitable for gaze/attention cues, filtering non-frontal faces, and AR
alignment rather than precise metrology.

## Face Classification (Smile & Eye-Open)

In `FaceDetectionMode.full`, each `Face` is classified by MediaPipe's
Blendshape V2 model into 52 expression coefficients, from which this package
exposes the same smile and eye-open likelihoods as Google ML Kit, plus the full
coefficient set (which ML Kit does not provide):

| Getter | Range | Meaning |
|--------|-------|---------|
| `smilingProbability` | 0.0 to 1.0 | mean of the `mouthSmileLeft`/`mouthSmileRight` blendshapes |
| `leftEyeOpenProbability` | 0.0 to 1.0 | `1 - eyeBlinkLeft` (the subject's left eye) |
| `rightEyeOpenProbability` | 0.0 to 1.0 | `1 - eyeBlinkRight` (the subject's right eye) |
| `blendshapes` | `FaceBlendshapes?` | all 52 coefficients, indexed by the `Blendshape` enum |

```dart
final faces = await detector.detectFacesFromBytes(bytes,
    mode: FaceDetectionMode.full);
for (final face in faces) {
  // null in fast/standard modes, or if the stage could not run.
  final double? smile = face.smilingProbability;
  final double? leftOpen = face.leftEyeOpenProbability;
  final double? rightOpen = face.rightEyeOpenProbability;
  if (smile != null) {
    print('smile $smile  eyesOpen $leftOpen / $rightOpen');
  }

  // All 52 coefficients (a superset of ML Kit), indexed by name:
  final FaceBlendshapes? bs = face.blendshapes;
  if (bs != null) {
    final double jawOpen = bs[Blendshape.jawOpen];
    final double browUp = bs[Blendshape.browInnerUp];
    print('jawOpen $jawOpen  browInnerUp $browUp');
  }
}
```

**Migrating from ML Kit.** ML Kit's `smilingProbability`,
`leftEyeOpenProbability` and `rightEyeOpenProbability` require
`enableClassification` on the `FaceDetectorOptions`. Here there is no separate
flag: run in `FaceDetectionMode.full` and the values are populated (the model
is a 292-input / 52-output MLP that runs in well under a millisecond, so there
is no added cost worth gating). The getters return `null` in `fast`/`standard`
modes, mirroring ML Kit's `null` when classification is disabled.

**Left/right are subject-relative.** As in ML Kit and ARKit,
`leftEyeOpenProbability` refers to the **subject's** left eye, i.e. the eye that
appears on the **right** side of an unmirrored image. This is the opposite eye
from `face.eyes?.leftEye`, which is image-relative. If your app horizontally
flips frames before detection (common for a selfie preview), subject left/right
swap, exactly as they do in ML Kit.

These are model confidences, not geometric measurements, and are independent: a
wink yields one low and one high eye value, and a smile with closed eyes is
representable. Like ML Kit's classifications, they are most reliable on
near-frontal faces (ML Kit only computes them for a Euler Y between -18 and 18
degrees); this model degrades more gracefully but still favors frontal poses.

## Face Mesh

<img src="assets/screenshots/mesh-ex1.png" width="600" alt="Face Mesh">

The `mesh` property returns a `FaceMesh` object containing 468 facial landmark points with both
2D and 3D coordinate access. These points map to specific facial features and can be used for
precise face tracking and rendering.

### Accessing Mesh Points

  ```dart
  import 'package:face_detection_tflite/face_detection_tflite.dart';

  final FaceMesh? mesh = face.mesh;

  if (mesh != null) {
    // Get mesh points
    final points = mesh.points;

    // Total number of points (always 468)
    print('Mesh points: ${points.length}');

    // Iterate through all points (all mesh points have z-coordinates)
    for (int i = 0; i < points.length; i++) {
      final point = points[i];
      print('Point $i: (${point.x}, ${point.y}, ${point.z})');
    }

    // Access individual points using index operator
    final noseTip = mesh[1];     // Nose tip point
    final leftEye = mesh[33];    // Left eye point
    final rightEye = mesh[263];  // Right eye point
  }
  ```

### Accessing 3D Depth Information

All face mesh points include x, y, and z coordinates. The z coordinate represents
relative depth (scale-dependent). 3D coordinates are always computed for mesh and iris landmarks.

  ```dart
  import 'package:face_detection_tflite/face_detection_tflite.dart';

  final FaceMesh? mesh = face.mesh;

  if (mesh != null) {
    // Get all points
    final points = mesh.points;

    // Iterate through all points (all mesh points have x, y, and z)
    for (final point in points) {
      print('Point: (${point.x}, ${point.y}, ${point.z})');
    }

    // Access individual points directly using index operator
    final noseTip = mesh[1];
    print('Nose tip depth: ${noseTip.z}');
  }
  ```

## Face Contours

Named facial contours, mirroring Google ML Kit's `FaceContourType`. Each
contour is an ordered group of mesh points you can connect to draw the outline
of a facial feature. Read them with `face.getContour(type)` (or `face.contours`
for all of them at once):

```dart
final faces = await detector.detectFacesFromBytes(bytes,
    mode: FaceDetectionMode.standard); // any mode that computes a mesh

for (final face in faces) {
  // null in fast mode (no mesh); otherwise the ordered points in pixels.
  final List<Point>? oval = face.getContour(FaceContourType.face);
  if (oval != null) {
    for (int i = 0; i < oval.length - 1; i++) {
      canvas.drawLine(
        Offset(oval[i].x, oval[i].y),
        Offset(oval[i + 1].x, oval[i + 1].y),
        paint,
      );
    }
  }

  // Or grab everything at once (null in fast mode):
  final Map<FaceContourType, List<Point>>? all = face.contours;
}
```

### Available contours

| `FaceContourType` | Points | Feature |
|-------------------|:------:|---------|
| `face` | 36 | Face oval / silhouette |
| `leftEyebrowTop` / `leftEyebrowBottom` | 5 each | Subject's left eyebrow (upper / lower edge) |
| `rightEyebrowTop` / `rightEyebrowBottom` | 5 each | Subject's right eyebrow (upper / lower edge) |
| `leftEye` / `rightEye` | 16 each | Eye outline (full ring) |
| `upperLipTop` / `upperLipBottom` | 11 each | Upper lip (outer edge / inner mouth line) |
| `lowerLipTop` / `lowerLipBottom` | 11 each | Lower lip (inner mouth line / outer edge) |
| `noseBridge` | 6 | Nose bridge, between the eyes down to the tip |
| `noseBottom` | 5 | Nose base across the nostrils |
| `leftCheek` / `rightCheek` | 1 each | Center of each cheek |

Key things to know:

- **Requires a mesh.** Contours are read off the 468-point mesh, so they are
  populated in `FaceDetectionMode.standard` and `full`. In `fast` mode there is
  no mesh, so `getContour` and `contours` return `null` (mirroring ML Kit's
  `null` when contours are disabled).
- **Left/right are subject-relative.** As in ML Kit, `leftEye` is the
  **subject's** left eye, which appears on the **right** of an unmirrored image.
  This is the same convention as `leftEyeOpenProbability`, and the opposite of
  image-relative `eyes?.leftEye`.
- **Derived from MediaPipe, not ML Kit's contour model.** The points come from
  Google MediaPipe's canonical `FACEMESH_*` connection sets, so the semantic
  groups match ML Kit's `FaceContourType`, but the exact point counts and
  ordering follow MediaPipe. The raw index tables are exposed as
  `faceContourMeshIndices` if you want to map or extend them yourself. Because
  the full 468-point mesh is always available via `face.mesh`, you are never
  limited to these named groups.

## Eye Tracking (Iris + Eye Mesh)

The `eyes` property returns comprehensive eye tracking data for both eyes in absolute pixel
coordinates. Only available in FaceDetectionMode.full.

### Iris Detection

<img src="assets/screenshots/iris-detection-ex2.png" width="600" alt="Iris Detection">

Each eye includes an iris center point and 4 contour points outlining the iris boundary.

```dart
final EyePair? eyes = face.eyes;
final Eye? leftEye = eyes?.leftEye;

if (leftEye != null) {
  final irisCenter = leftEye.irisCenter;
  print('Iris center: (${irisCenter.x}, ${irisCenter.y})');

  for (final point in leftEye.irisContour) {
    print('Iris contour: (${point.x}, ${point.y})');
  }
}
```

### Eye Contour

<img src="assets/screenshots/eyecontour-ex1.png" width="600" alt="Eye Contour">

The eyelid contour consists of 15 points outlining the visible eyelid. Connect them using `eyeLandmarkConnections`:

```dart
final List<Point> eyelidOutline = leftEye.contour;

for (final connection in eyeLandmarkConnections) {
  final p1 = eyelidOutline[connection[0]];
  final p2 = eyelidOutline[connection[1]];
  canvas.drawLine(
    Offset(p1.x, p1.y),
    Offset(p2.x, p2.y),
    paint,
  );
}
```

### Eye Area Mesh (71-Point)

<img src="assets/screenshots/eyemesh-ex1.png" width="600" alt="Eye Area Mesh">

71 landmarks covering the entire eye region. Note: The facial mesh and eye area mesh are separate.

```dart
final Eye? leftEye = face.eyes?.leftEye;

if (leftEye != null) {
  for (final point in leftEye.mesh) {
    print('Eye mesh point: (${point.x}, ${point.y})');
  }
}
```

## Face Detection Modes

This package supports three detection modes that determine which facial features are detected:

| Mode | Features | Est. Time per Face* |
|------|----------|---------------------|
| **Full** (default) | Bounding boxes, landmarks, 468-point mesh, named contours, eye tracking (iris + 71-point eye mesh), classification (smile / eye-open / 52 blendshapes) | ~8ms                |
| **Standard** | Bounding boxes, landmarks, 468-point mesh, named contours | ~5ms                |
| **Fast** | Bounding boxes, landmarks | ~3.5ms              |

*Measured on Apple Silicon (M-series) with the default CPU (XNNPACK) engine: a single face at 1280x853, mean of 10 runs after warmup. Performance scales with image size and number of faces, and varies with hardware.

### Code Examples

The Face Detection Mode can be set using the `mode` parameter. Defaults to FaceDetectionMode.full.

```dart
// Full mode (default): bounding boxes, 6 basic landmarks + mesh + comprehensive eye tracking
// note: in full mode, landmarks.leftEye and landmarks.rightEye are replaced with
// iris-refined coordinates, providing significantly more accurate eye positions
// compared to the raw detection keypoints used in fast/standard modes.
// use full mode when precise eye tracking (iris center, contour, eyelid shape) is required.
await fd.detectFacesFromBytes(bytes, mode: FaceDetectionMode.full);

// Standard mode: bounding boxes, 6 basic landmarks + mesh. inference time
// is faster than full mode, but slower than fast mode.
await fd.detectFacesFromBytes(bytes, mode: FaceDetectionMode.standard);

// Fast mode: bounding boxes + 6 basic landmarks only. fastest inference
// time of the three modes.
await fd.detectFacesFromBytes(bytes, mode: FaceDetectionMode.fast);
```

Try the [sample code](https://pub.dev/packages/face_detection_tflite/example) from the pub.dev example tab to easily compare
modes and inferences timing.

## Detection Models

This package supports multiple detection models optimized for different use cases:

| Model | Best For | 
|-------|----------|
| **backCamera** (default) | Group shots, distant faces, rear camera | 
| **frontCamera** | Selfies, close-up portraits, front camera | 
| **shortRange** | Close-range faces (within ~2m) |
| **full** | Mid-range faces (within ~5m) |
| **fullSparse** | Mid-range faces with faster inference (~30% speedup) | 

### Code Examples

The model can be set using the `model` parameter on either `FaceDetector.create()` or `initialize()`. Defaults to `FaceDetectionModel.backCamera`.

```dart
// One-step with create()
final detector = await FaceDetector.create(model: FaceDetectionModel.frontCamera);

// Or two-step with initialize(), same options
final detector = FaceDetector();
await detector.initialize(model: FaceDetectionModel.frontCamera);
```

Available models:

```dart
FaceDetectionModel.backCamera    // (default) larger model, group shots, smaller faces
FaceDetectionModel.frontCamera   // selfies, close-up portraits
FaceDetectionModel.shortRange    // short-range images (faces within ~2m)
FaceDetectionModel.full          // mid-range images (faces within ~5m)
FaceDetectionModel.fullSparse    // same quality as full, ~30% faster on CPU
                                 // (slightly higher precision, slightly lower recall)
```

## Live Camera Detection

<img src="assets/screenshots/livecamera_ex1.gif" width="600" alt="Live Camera Detection">

For real-time face detection from a camera feed, use `detectFacesFromCameraImage`. All processing runs off the UI thread.

> **Desktop (Windows / macOS / Linux):** You must also add [`camera_desktop`](https://pub.dev/packages/camera_desktop) to your `pubspec.yaml`, otherwise `startImageStream` throws `UnimplementedError: onStreamedFrameAvailable() is not implemented`.
> ```yaml
> dependencies:
>   camera: ^0.12.0
>   camera_desktop: ^3.0.0   # required for Windows, macOS, and Linux streaming
> ```
>
> The frame's byte order (BGRA or RGBA) is read from `CameraImage.format.raw`, so camera_desktop 1.x, 2.x and 3.x all work without an `isBgra` argument.

```dart
import 'package:camera/camera.dart';
import 'package:face_detection_tflite/face_detection_tflite.dart';

final detector = await FaceDetector.create(model: FaceDetectionModel.frontCamera);

final cameras = await availableCameras();
final camera = CameraController(
  cameras.first,
  ResolutionPreset.medium,
  enableAudio: false,
  imageFormatGroup: ImageFormatGroup.yuv420, // prevents JPEG fallback on Android; ignored on desktop
);
await camera.initialize();

camera.startImageStream((CameraImage image) async {
  final faces = await detector.detectFacesFromCameraImage(
    image,
    // rotation: rotationForFrame(...), // recommended on Android/iOS
    mode: FaceDetectionMode.fast,
    maxDim: 640,
  );
  // Process faces...
});
```

Tips:
- Pass `rotation:` on Android/iOS so the detector sees upright frames. Use `rotationForFrame(...)` to compute the correct value from sensor orientation and device orientation. On desktop frames are always upright so omit it.
- Pass `maxDim: 640` to downscale frames before inference. Recommended: full-res frames waste bandwidth since the model input is much smaller.
- Use `FaceDetectionMode.fast` for real-time performance.
- Mirror the overlay on the front camera to match `CameraPreview`'s auto-mirrored texture.
- For segmentation or advanced use, the two-step API is `prepareCameraFrame(...)` + `detectFacesFromCameraFrame(...)` (or the `...WithSegmentationFromCameraFrame` variant).

### Production pipeline

The snippet above is the minimum. A real live-camera screen also needs to drop
frames it cannot keep up with, track orientation as the device rotates, and map
results onto a preview that is cropped and possibly mirrored. `flutter_litert`
ships all of that, and this package's example app wires it together:

```dart
import 'package:flutter_litert/flutter_litert.dart';

final _throttle = FrameThrottle();   // drop frames while one is in flight
final _fps = FpsCounter();

void _onFrame(CameraImage image) {
  _throttle.run(() async {
    final rotation = rotationForFrame(
      width: image.width,
      height: image.height,
      sensorOrientation: camera.sensorOrientation,
      isFrontCamera: camera.lensDirection == CameraLensDirection.front,
      deviceOrientation: controller.value.deviceOrientation,
    );

    // The coordinate space results come back in. Map the overlay against
    // THIS, not the raw CameraImage size.
    final size = detectionSize(
      width: image.width, height: image.height,
      rotation: rotation, maxDim: 640,
    );

    final faces = await detector.detectFacesFromCameraImage(
      image,
      rotation: rotation,
    mode: FaceDetectionMode.fast,
      maxDim: 640,
    );

    if (_fps.tick() && mounted) setState(() => fps = _fps.fps);
    if (mounted) setState(() { this.faces = faces; imageSize = size; });
  });
}
```

And in the overlay painter, one transform handles cover-fit cropping and
front-camera mirroring:

```dart
final t = CoverFitTransform.cover(
  sourceWidth: imageSize.width,
  sourceHeight: imageSize.height,
  viewWidth: size.width,
  viewHeight: size.height,
  mirror: isFrontCamera,
);
canvas.drawCircle(t.map(p.x, p.y), t.scaleLength(3), paint);
```

Without `FrameThrottle`, inference queues behind the stream and the overlay
drifts steadily further behind reality while the frame rate still looks healthy.

### The example app is the reference implementation

The [example app](https://pub.dev/packages/face_detection_tflite/example) ships a complete, working live-camera screen
and is the best place to see these pieces used together in real code:

- frame throttling and FPS reporting
- orientation handling across all four device orientations
- front/back camera switching with correct mirroring
- cover-fit overlay mapping via `CoverFitTransform`
- running inference off the UI thread in a detection isolate

`face_detection_tflite`, `pose_detection`, `hand_detection`, and
`object_detection` all follow the same structure, so the pattern transfers
directly between them. See the
[Live camera](https://pub.dev/packages/flutter_litert#live-camera) section of
`flutter_litert` for the underlying helpers.

## Background Processing

All inference runs automatically in a background isolate: the UI thread is never blocked during detection, mesh computation, iris tracking, or embedding generation. No special configuration is needed; `FaceDetector` handles isolate management internally.

## Temporal Face Tracking

Enable geometric tracking to keep the same ID attached to a moving face across
sequential camera or video frames. This example is for native platforms; see
[On web](#on-web) below for the browser equivalent.

```dart
final detector = await FaceDetector.create(enableTracking: true);
var processingFrame = false;

camera.startImageStream((image) async {
  // Drop frames while inference is busy so a real-time stream cannot build
  // an ever-growing queue of stale frames.
  if (processingFrame) return;
  processingFrame = true;
  try {
    final faces = await detector.detectFacesFromCameraImage(
      image,
      mode: FaceDetectionMode.fast,
      maxDim: 640,
    );

    for (final face in faces) {
      print('face ${face.trackingId} at ${face.boundingBox.center}');
    }
  } finally {
    processingFrame = false;
  }
});
```

`Face.trackingId` is non-null only when tracking is enabled. IDs remain stable
when detector output order changes and survive brief detector dropouts. All
tracking-enabled detection calls on one detector are sequenced in invocation
order, including the combined detection + segmentation APIs.

Call `detector.resetTracking()` before switching cameras, videos, or unrelated
image sequences. Tracking uses bounding-box position, size, and motion; it is
not face recognition and cannot identify someone who leaves and later returns.

### On web

Tracking works identically on web, but the entry points differ:
`detectFacesFromCameraImage` and `detectFacesFromCameraFrame` throw
`UnsupportedError` in the browser. Feed frames from a `<video>` element with
`detectFacesFromVideo`, or pass encoded bytes to `detectFacesFromBytes`:

```dart
final detector = await FaceDetector.create(enableTracking: true);
var processingFrame = false;

Future<void> onAnimationFrame(web.HTMLVideoElement video) async {
  // Same frame-dropping rule as native: skip while inference is busy.
  if (processingFrame) return;
  processingFrame = true;
  try {
    final faces = await detector.detectFacesFromVideo(
      video,
      mode: FaceDetectionMode.fast,
    );

    for (final face in faces) {
      print('face ${face.trackingId} at ${face.boundingBox.center}');
    }
  } finally {
    processingFrame = false;
  }
}
```

`maxMissedFrames` matters more on web than on native, because a web frame
typically costs several times what a native one does, so the same ID is
retired after less wall-clock time. See below.

### Tuning dropout tolerance

`maxMissedFrames` controls how many **processed** frames a face may go
undetected before its ID is retired. It defaults to `kDefaultMaxMissedFrames`
(3).

```dart
final detector = await FaceDetector.create(
  enableTracking: true,
  maxMissedFrames: 8,
);
```

The count is in frames the detector actually ran, not wall-clock time and not
camera frames your app skipped: a frame dropped before it reaches the detector
never ages a track. That distinction matters for the pattern above, which skips
frames while inference is busy. If each processed frame costs 70ms, the default
of 3 retires an ID after roughly a fifth of a second of non-detection, which a
face turning away or briefly occluded can easily exceed. Raise it when frames
are processed far apart; lower it (`0` retires on the first miss) when you would
rather see a new ID than risk an ID surviving onto a different person.

Passing a negative value throws `ArgumentError` before any model loads.

## Face Recognition (Embeddings) 

The embedding model is a biometric model: Intel's `face-reidentification-retail-0095` (Apache 2.0 weights; see [About the face embedding model](#about-the-face-embedding-model) for its training data and your data-protection duties). It loads on the first embedding call, never before.

Generate 256-dimensional, L2-normalised identity vectors to compare faces across images. Useful for identifying the same person in different photos. Embeddings from 6.x (`mobilefacenet.tflite`, 192 values) are not comparable with these: re-embed stored faces.

Alignment is handled for you: pass the full image plus the detected `Face`, and the library uses the face's landmarks (both eyes, the nose tip and the mouth centre) to fit a similarity transform to the model's face template and affine-warp a 128x128 crop that is fed to the embedding model. You do not need to crop or align the face yourself. This corrects in-plane rotation and scale (not yaw/pitch), and applies to every embedding method (`getFaceEmbedding`, `getFaceEmbeddingFromMat`, `getFaceEmbeddingFromMatBytes`, `getFaceEmbeddings`). The `Face` must be a real detection result with eye landmarks, or the call throws.

```dart
final detector = await FaceDetector.create();

// Full mode gives the most accurate eye alignment for embeddings.
// Standard mode is a good balance; fast mode is fastest but least accurate.
final refFaces = await detector.detectFacesFromBytes(photo1Bytes, mode: FaceDetectionMode.full);
final refEmbedding = await detector.getFaceEmbedding(refFaces.first, photo1Bytes);

// Compare against faces in another photo
final faces = await detector.detectFacesFromBytes(photo2Bytes, mode: FaceDetectionMode.full);
for (final face in faces) {
  final embedding = await detector.getFaceEmbedding(face, photo2Bytes);
  final similarity = FaceDetector.compareFaces(refEmbedding, embedding);
  print('Similarity: ${similarity.toStringAsFixed(2)}'); // -1.0 to 1.0
}

await detector.dispose();
```

**Similarity thresholds** (cosine similarity, measured on LFW and AgeDB-30 with this package's alignment):
- `>= 0.34`, same person at a false accept rate of 1 in 1,000 on LFW (a good default for verification)
- `>= 0.27`, the most accurate single threshold on LFW
- `>= 0.22`, the most accurate single threshold on AgeDB-30 (large age gaps); more false matches
- Below `0.22`, different people

Pick a higher threshold when a false match costs more than a missed one.

Also available: `FaceDetector.faceDistance()` for Euclidean distance, and batch processing with `getFaceEmbeddings()`.

For camera streams or when you already have a decoded `cv.Mat`, use `getFaceEmbeddingFromMat()` to avoid re-encoding overhead. If you have raw pixel bytes (e.g. from an image pipeline), use `getFaceEmbeddingFromMatBytes()` for the fastest path.

## Selfie Segmentation

Separate people from backgrounds using MediaPipe Selfie Segmentation. Useful for virtual backgrounds, portrait effects, and background blur.

| Binary | Multiclass (6 Classes) |
|--------|------------------------|
| ![Segmentation Binary](assets/screenshots/segmentation-binary-ex1.png) | ![Segmentation Multiclass](assets/screenshots/segmentation-multiclass-ex1.png) |

### Standalone Usage 

```dart
import 'package:face_detection_tflite/face_detection_tflite.dart';

final segmenter = await SelfieSegmentation.create();

final mask = await segmenter.callFromBytes(imageBytes);

// mask.width, mask.height: mask dimensions (model resolution)
// mask.at(x, y): probability (0.0-1.0) that pixel is a person

// Convert to binary mask (0 or 255)
final binary = mask.toBinary(threshold: 0.5);

// Convert to grayscale (0-255)
final grayscale = mask.toUint8();

// Upsample to original image size
final fullSize = mask.upsample();

segmenter.dispose();
```

### With FaceDetector

```dart
// One-step: initialize detection + segmentation together
final detector = await FaceDetector.create(withSegmentation: true);

// Or initialize segmentation separately after creating the detector:
// final detector = await FaceDetector.create();
// await detector.initializeSegmentation();

// Defaults to SegmentationConfig.safe (CPU-only, 1024 max output).
// On iOS/desktop, pass `segmentationConfig: SegmentationConfig.performance` for
// hardware acceleration.

final mask = await detector.getSegmentationMask(imageBytes);
// Use mask for background replacement...

await detector.dispose();
```

#### Faces + mask in one call

If you need both the faces and the mask from a single frame, use
`detectFacesWithSegmentation()`. It runs detection and segmentation together and
returns a `DetectionWithSegmentationResult`:

```dart
final result = await detector.detectFacesWithSegmentation(imageBytes);

final List<Face> faces        = result.faces;
final SegmentationMask? mask  = result.segmentationMask; // null if unavailable

// Per-stage timings (milliseconds)
print('Detection:    ${result.detectionTimeMs}ms');
print('Segmentation: ${result.segmentationTimeMs}ms');
print('Total:        ${result.totalTimeMs}ms');
```

`totalTimeMs` is the **larger** of the two stage times, not their sum, because
detection and segmentation run concurrently.

### Model Variants

| Model | Input Size | Output | Best For |
|-------|------------|--------|----------|
| **general** (default) | 256×256 | Binary | Portraits, square images |
| **landscape** | 144×256 | Binary | Wide images, video streams |
| **multiclass** | 256×256 | 6 classes | Body part segmentation |

```dart
// Use landscape model for video
final videoSegmenter = await SelfieSegmentation.create(
  config: SegmentationConfig(model: SegmentationModel.landscape),
);

// Use multiclass for body part segmentation
final multiclassSegmenter = await SelfieSegmentation.create(
  config: SegmentationConfig(model: SegmentationModel.multiclass),
);
```

### Multiclass Segmentation

The `multiclass` model segments images into 6 body part classes:

| Class Index | Class Name | Description |
|-------------|------------|-------------|
| 0 | Background | Non-person pixels |
| 1 | Hair | Hair regions |
| 2 | Body Skin | Arms, hands, legs (exposed skin) |
| 3 | Face Skin | Face and neck skin |
| 4 | Clothes | Clothing regions |
| 5 | Other | Accessories, hats, glasses, etc. |

```dart
final segmenter = await SelfieSegmentation.create(
  config: SegmentationConfig(model: SegmentationModel.multiclass),
);

final mask = await segmenter.callFromBytes(imageBytes);

// Check if we got a multiclass mask
if (mask is MulticlassSegmentationMask) {
  // Access individual class probability masks
  final hairMask = mask.hairMask;           // Float32List of probabilities
  final faceSkinMask = mask.faceSkinMask;
  final bodySkinMask = mask.bodySkinMask;
  final clothesMask = mask.clothesMask;
  final backgroundMask = mask.backgroundMask;
  final otherMask = mask.otherMask;

  // Or access by index
  final hairMask2 = mask.classMask(1);  // Same as hairMask

  // The base mask.data still contains combined person probability
  final combinedPerson = mask.at(x, y);
}

segmenter.dispose();
```

## Web (Flutter Web)

This package supports Flutter Web using the same package import:

```dart
import 'package:face_detection_tflite/face_detection_tflite.dart';
```

The following methods work on web: `detectFacesFromBytes(bytes)` and `getSegmentationMask(bytes)`. Methods that require native OpenCV or isolate infrastructure (`detectFacesFromFilepath`, `detectFacesFromMat`, `detectFacesFromMatBytes`, `detectFacesFromCameraImage`, `detectFacesFromCameraFrame`, all face embedding methods (`getFaceEmbedding`, `getFaceEmbeddings`, `compareFaces`, `faceDistance`, etc.), and segmentation Mat/camera variants) throw `UnsupportedError` on web.

On web, load image bytes from a file picker, drag-and-drop, or network response and pass them to `detectFacesFromBytes(imageBytes)`:

```dart
final detector = await FaceDetector.create();

final List<Face> faces = await detector.detectFacesFromBytes(imageBytes);

await detector.dispose();
```

### Web (LiteRT.js + WebGPU, default)

LiteRT.js is the default web runtime, no extra configuration needed. It prefers WebGPU and falls back to SIMD-optimized WASM automatically on unsupported browsers:

```dart
final detector = await FaceDetector.create(
  // liteRtAccelerator defaults to 'auto': prefers WebGPU, falls back to WASM.
);
```

`liteRtAccelerator` accepts:

| Value | Behavior |
|---|---|
| `'auto'` (default) | Try WebGPU; if compile fails (no `navigator.gpu`, or unsupported ops) fall back to WASM. |
| `'webgpu'` | Request WebGPU; falls back to WASM if WebGPU compile fails. |
| `'wasm'` | Use SIMD-optimized WASM. Use this to opt out of GPU even when available. |

To opt into the legacy `tflite-js` runtime, pass `useLiteRt: false` to `FaceDetector.create()` or `initialize()`.

If you need to self-host the runtime (offline, strict CSP, or to pin a specific build), call `flutter_litert`'s `configureLiteRtLoader(moduleUrl: ..., wasmUrl: ...)` before any `FaceDetector.create`, or set `autoLoad: false` and load it from your own `<script>` tag instead.

### Separate `example_web` app

The repository keeps the browser demo in `example_web/` (separate from `example/`) because the web sample uses browser-specific APIs (HTML file picker + canvas overlay) and includes a live webcam mode via `getUserMedia`. Copy from <a href="https://github.com/hugocornellier/face_detection_tflite/blob/main/example_web/lib/main.dart" target="_blank">example_web/lib/main.dart</a> as a starting point.

Run the web demo locally:

```bash
cd example_web
flutter pub get
flutter run -d chrome
```

Build for web:

```bash
cd example_web
flutter build web
```

## Requirements

- Dart 3.10+ and Flutter 3.47.5+ (`dartcv4 2.3.3` needs `meta 1.19.0`, which
  older `flutter_test` pins rule out).
- Android `minSdk` 24 and iOS 15.0 or newer, which `flutter_litert` 4.x needs.
  Both are Flutter's defaults for new apps.
- iOS builds on Xcode 27 need an iOS 15 deployment target. Set the Runner
  target (and `platform :ios` in `ios/Podfile`) to 15.0 or newer, add the block
  below to your app's `pubspec.yaml`, then run `flutter clean`:

  ```yaml
  hooks:
    user_defines:
      dartcv4:
        ios:
          deployment_target: '15.0'
  ```

  This has to live in the app: Dart only reads hook user-defines from the root
  package, so `face_detection_tflite` cannot set it for you.

## Performance

### Hardware Acceleration

`FaceDetector` runs on one of two inference engines, selected at init:

- **Interpreter** (default). Classic TFLite. CPU via XNNPACK on every platform. GPU only via the platform delegates below, which are deprecated and platform-limited.
- **CompiledModel** (opt-in: `useCompiledModel: true`). LiteRT Next. Auto-selects GPU/NPU with automatic CPU fallback on every platform, and it is faster on CPU too (parity-checked: roughly 1.4x to 3.5x vs the plain Interpreter, at or above XNNPACK on most models).

| Platform | Interpreter GPU (default engine) | CompiledModel GPU (`useCompiledModel: true`) |
|----------|:---:|:---:|
| Android | ❌ CPU only (XNNPACK)* | ✅ |
| iOS / macOS | ✅ Metal* | ✅ |
| **Windows / Linux** | ❌ CPU only (XNNPACK) | ✅ |
| Web | WebGPU via `liteRtAccelerator` | (n/a) |

> \*flutter_litert 4.0.0 removed the Android Interpreter GPU delegate (`GpuDelegateV2`), because LiteRT 2.x has none, so on Android `PerformanceConfig.gpu()` runs XNNPACK and the GPU is reached through CompiledModel. The Metal delegate on iOS and macOS is unchanged. **On Windows and Linux, GPU is available only through CompiledModel**, because the Interpreter has no desktop GPU delegate.

```dart
// Default (Interpreter): CPU everywhere; GPU on Apple only.
final detector = await FaceDetector.create();

// CompiledModel: GPU/NPU where available, automatic CPU fallback.
// This is the only GPU path on Windows and Linux.
final detector = await FaceDetector.create(useCompiledModel: true);
```

### Accelerator selection (CompiledModel)

When `useCompiledModel: true`, two optional parameters control the LiteRT Next backend. They have no effect on the default Interpreter engine.

- `accelerators` (`Set<Accelerator>`, default `{Accelerator.gpu, Accelerator.cpu}`). The accelerators the backend may use. The runtime picks the fastest available and falls back through the set. If none initialize it throws, so include `Accelerator.cpu` to guarantee a fallback. The default requests GPU with CPU fallback.
- `precision` (`Precision`, default `Precision.fp16`). Numeric precision for the compiled graph. `Precision.fp32` trades speed for accuracy.

```dart
// CPU only, using CompiledModel's fast CPU runtime.
await FaceDetector.create(
  useCompiledModel: true,
  accelerators: {Accelerator.cpu},
);

// GPU only. Throws if the GPU backend cannot initialize.
await FaceDetector.create(
  useCompiledModel: true,
  accelerators: {Accelerator.gpu},
);

// NPU first, CPU fallback, at fp32 precision.
await FaceDetector.create(
  useCompiledModel: true,
  accelerators: {Accelerator.npu, Accelerator.cpu},
  precision: Precision.fp32,
);
```

`initializeSegmentation()` accepts the same `accelerators` and `precision` parameters. Under CompiledModel, the iris model always runs on CPU for numerical stability, regardless of the `accelerators` you request. `Accelerator` and `Precision` are exported from the package.

### Advanced Performance Configuration

`performanceConfig` tunes the **Interpreter** engine only. It has no effect when `useCompiledModel: true`.

```dart
// Auto mode (default): optimal for each platform
final detector = await FaceDetector.create();

// Force XNNPACK (all native platforms)
final detector = await FaceDetector.create(
  performanceConfig: PerformanceConfig.xnnpack(numThreads: 4),
);

// Force the Interpreter GPU delegate (Metal on Apple; XNNPACK on Android since flutter_litert 4.0.0; prefer CompiledModel)
final detector = await FaceDetector.create(
  performanceConfig: PerformanceConfig.gpu(),
);

// CPU-only (maximum compatibility)
final detector = await FaceDetector.create(
  performanceConfig: PerformanceConfig.disabled,
);
```

### Encoded Image Bytes Example

If you already hold the bytes of an encoded image file (JPEG, PNG, etc.), for example from a network response or a file picker, pass them straight to `detectFacesFromBytes()`. The bytes are decoded inside the detection isolate:

```dart
// The bytes ARE a compressed image file: the contents of a .jpg/.png/...
// e.g. a network download, an asset, or a picked file (no path on disk).
final Uint8List imageBytes = await http.readBytes(Uri.parse(imageUrl));

final faces = await detector.detectFacesFromBytes(imageBytes);
```

This is the right choice whenever your source is a compressed image rather than raw pixels. For raw (already-decoded) pixels, use [detectFacesFromMatBytes](#raw-pixel-bytes-example) instead.

### Direct Mat Example

For live camera streams, you can bypass image encoding/decoding entirely by passing a `Mat` directly to `detectFacesFromMat()`:

```dart
import 'package:face_detection_tflite/face_detection_tflite.dart';

Future<void> processFrame(Mat frame) async {
  final detector = await FaceDetector.create(model: FaceDetectionModel.frontCamera);

  // Direct Mat input: fastest for video streams
  final faces = await detector.detectFacesFromMat(frame, mode: FaceDetectionMode.fast);

  frame.dispose(); // always dispose Mats after use
  await detector.dispose();
}
```

**When to use `Mat` input:**
- You already have a decoded `cv.Mat` from another OpenCV pipeline
- You need to preprocess images with OpenCV before detection

For live camera streams, prefer `detectFacesFromCameraImage(...)`: it keeps all `cvtColor` / `rotate` / downscale work inside the detection isolate rather than on the UI thread.

**For all other cases**, pass image bytes (`Uint8List`) to `detectFacesFromBytes()`.

### Raw Pixel Bytes Example

If you already have raw pixel data as a `Uint8List` (e.g. from an isolate worker or image processing pipeline), use `detectFacesFromMatBytes()` to skip constructing a `cv.Mat` on the calling thread entirely:

```dart
// The bytes are ALREADY-decoded pixels (no file header), e.g. straight from a
// cv.Mat buffer or a worker isolate. Dimensions can't be inferred, so pass them.
final cv.Mat mat = ...;            // some decoded image
final Uint8List rawPixels = mat.data;
final int width = mat.cols;
final int height = mat.rows;

final faces = await detector.detectFacesFromMatBytes(
  rawPixels,
  width: width,
  height: height,
  // matType: 16 (CV_8UC3/BGR) is the default
);
```

This is the fastest path when you already have raw pixel bytes: the data is transferred to the background isolate via zero-copy `TransferableTypedData`, and the `cv.Mat` is reconstructed there instead of on the calling thread.

### Memory Considerations

`FaceDetector` holds all TFLite models (~26-40MB for full pipeline) in a background isolate. Always call `dispose()` when finished to release these resources. Image data is transferred using zero-copy `TransferableTypedData`, minimizing memory overhead.

## MLKit Comparison Benchmark

<a id="mlkit-comparison-benchmark"></a>

The benchmark test ([`example/integration_test/mlkit_benchmark_test.dart`](example/integration_test/mlkit_benchmark_test.dart)) compares `face_detection_tflite` against `google_mlkit_face_detection`, which the example declares as a dev dependency. Because `google_mlkit_face_detection` does not support Swift Package Manager (as of May 2026 it ships a CocoaPods podspec only), the iOS example is built with CocoaPods. Flutter configures this automatically when you build or test the example, so no manual `pod install` step is needed. The published `face_detection_tflite` plugin is pure Dart and uses Swift Package Manager on every platform.

## Example

The [sample code](https://pub.dev/packages/face_detection_tflite/example) from the pub.dev example tab includes a Flutter app demonstrating all features:

**Face Detection Demo:**
- Bounding boxes, landmarks, 468-point mesh, and comprehensive eye tracking
- Compare `FaceDetectionMode.fast`, `standard`, and `full` modes
- Real-time inference timing display

**Selfie Segmentation Demo:**
- Switch between `general`, `landscape`, and `multiclass` models
- Visualize individual body part masks (hair, face skin, clothes, etc.) with multiclass
- Adjustable threshold, binary/soft mask toggle, and color options
- Virtual background replacement demo in live camera mode

## Inspiration

At the time of development, there was no open-source solution for cross-platform, on-device face and landmark detection.
This package took inspiration and was ported from the original Python project **[patlevin/face-detection-tflite](https://github.com/patlevin/face-detection-tflite)**. Many thanks to the original author.
