import 'dart:typed_data';

import 'package:face_detection_tflite/face_detection_tflite.dart';

/// Loads the face models from this app's own assets, which
/// `dart run face_detection_tflite:download_models --all` fills (see the
/// README, "Getting the models"), and downloads any file that is not bundled.
/// Pass `FaceModelAssetLoader().call` instead to stay fully offline.
final Future<Uint8List> Function(String modelFileName) loadFaceModel =
    FaceModelAssetLoader(fallback: FaceModelDownloader().call).call;
