import 'package:face_detection_tflite/face_detection_tflite.dart';

/// Where the web example gets its model files: the copies bundled with
/// `dart run face_detection_tflite:download_models` (see the README, "Getting
/// the models"), and a verified download for any file that is not bundled.
/// One instance, so concurrent loads of a file share one download.
final FaceModels exampleModels = FaceModels.bundledThenDownload();
