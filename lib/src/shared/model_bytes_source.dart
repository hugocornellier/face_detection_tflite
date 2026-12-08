import 'package:flutter/services.dart' show rootBundle;
import 'dart:typed_data';

import 'model_bytes_loader.dart';

/// Loads one model's raw bytes, via [loader] when provided or from the
/// bundled package assets otherwise.
Future<Uint8List> loadModelBytesOrAsset(
  String modelFileName,
  ModelBytesLoader? loader,
) async {
  if (loader != null) {
    return loader(modelFileName);
  }
  final data = await rootBundle.load(
    'packages/face_detection_tflite/assets/models/$modelFileName',
  );
  return data.buffer.asUint8List();
}
