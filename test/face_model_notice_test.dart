// Reads the NOTICE file, so it runs on the VM only.
@TestOn('vm')
library;

import 'dart:io';

import 'package:face_detection_tflite/src/shared/face_model_notice.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('the registered notice is the NOTICE file', () {
    expect(faceModelNotice, File('NOTICE').readAsStringSync());
  });

  test(
    'the notice is registered once, under face_detection_tflite models',
    () async {
      registerFaceModelNotice();
      registerFaceModelNotice();
      final entries = await LicenseRegistry.licenses
          .where((e) => e.packages.contains('face_detection_tflite models'))
          .toList();
      expect(entries, hasLength(1));
      final text = entries.single.paragraphs.map((p) => p.text).join('\n');
      expect(text, contains('intel0095_float32.tflite'));
      expect(text, contains('Apache License, Version 2.0'));
    },
  );
}
