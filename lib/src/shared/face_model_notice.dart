import 'package:flutter/foundation.dart';

/// The text of this package's NOTICE file: the licences and credits of the
/// model files. A unit test checks that it equals the NOTICE file.
const String faceModelNotice = r'''face_detection_tflite
Copyright 2026 Hugo Cornellier

The Dart source code of this package is licensed under the Apache License,
Version 2.0. See LICENSE.

The model files this package uses are not part of the pub.dev package. They are
published as assets of the models-v2 release
(https://github.com/hugocornellier/face_detection_tflite/releases/tag/models-v2)
and mirrored at
https://huggingface.co/hugocornellier/face_detection_tflite-models
(commit 96674022f2dc9166b940e19d17408c50b320bb6a). Apps that bundle or
download them must keep the notices below.

--------------------------------------------------------------------------------
GOOGLE MEDIAPIPE MODELS (Apache License, Version 2.0)
--------------------------------------------------------------------------------

The following files were created by Google LLC as part of MediaPipe
(https://github.com/google-ai-edge/mediapipe) and are redistributed unmodified
under the Apache License, Version 2.0
(https://www.apache.org/licenses/LICENSE-2.0). Where a file was taken out of a
MediaPipe .task bundle (a zip archive), the member was extracted as stored, so
its bytes are exactly Google's. Some files carry a different file name than
upstream; their contents are unchanged.

    face_detection_front.tflite
        from https://storage.googleapis.com/mediapipe-assets/face_detection_short_range.tflite
    face_detection_short_range.tflite
        from https://storage.googleapis.com/mediapipe-assets/face_detection_short_range.tflite
    face_detection_back.tflite
        from https://github.com/google-ai-edge/mediapipe/blob/b133b0f200/mediapipe/models/face_detection_back.tflite
    face_detection_full_range.tflite
        from https://storage.googleapis.com/mediapipe-assets/modules/face_detection/face_detection_full_range.tflite
    face_detection_full_range_sparse.tflite
        from https://storage.googleapis.com/mediapipe-assets/modules/face_detection/face_detection_full_range_sparse.tflite
    face_landmark.tflite
        from https://storage.googleapis.com/mediapipe-assets/models/face_landmark.tflite
    iris_landmark.tflite
        from https://storage.googleapis.com/mediapipe-assets/iris_landmark.tflite
    face_blendshapes.tflite
        member face_blendshapes.tflite of
        https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
    selfie_segmenter.tflite
        from https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/1/selfie_segmenter.tflite
    selfie_segmenter_landscape.tflite
        from https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter_landscape/float16/1/selfie_segmenter_landscape.tflite
    selfie_multiclass.tflite
        from https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite

Google's model cards for these models are linked from README.md and archived
in doc/model_cards/. The MediaPipe source repository carries no NOTICE file of
its own.

--------------------------------------------------------------------------------
INTEL OPEN MODEL ZOO MODEL (Apache License, Version 2.0)
--------------------------------------------------------------------------------

    intel0095_float32.tflite
        face-reidentification-retail-0095, Copyright Intel Corporation,
        from the OpenVINO Open Model Zoo
        (https://github.com/openvinotoolkit/open_model_zoo,
        models/intel/face-reidentification-retail-0095, model files of
        release 2023.0), licensed under the Apache License, Version 2.0
        (https://www.apache.org/licenses/LICENSE-2.0).

Face embedding model (256 values). This package converted it from Intel's
PyTorch training checkpoint Mobilenet_se_focal_121000.pt
(https://download.01.org/openvinotoolkit/open_model_zoo/training_toolbox_pytorch/models/fr/Mobilenet_se_focal_121000.pt,
training code https://github.com/grib0ed0v/face_recognition.pytorch,
Apache-2.0). Changes made by this package (Apache-2.0 section 4(b)): an
input wrapper takes RGB in [-1, 1] and maps it to the RGB/255 the checkpoint
expects; the network was exported to ONNX and converted to a float32
TensorFlow Lite file. The weights themselves are unchanged.

Intel does not name the training data. It is most likely VGGFace2 (the
checkpoint's classifier has 9,131 classes, VGGFace2's identity count), which
Oxford published in 2019 "for commercial/research purposes under a Creative
Commons Attribution-ShareAlike 4.0 International License. The copyright
remains with the original owners of the image." and has since withdrawn.

It is a biometric model: apps that compute face embeddings have
data-protection duties whatever the model licence says. It is loaded only
when an app calls a face embedding method.

It replaces mobilefacenet.tflite (sirius-ai/MobileFaceNet_TF, trained on
InsightFace MS1M-V2, non-commercial research use only). Version 7.0.0 and
later of this package do not use that file. Versions 4.3.0 to 6.10.2 contain
and use it, and it is still attached to the older GitHub releases "models" and
"models-v1": treat it there as non-commercial research use only.
''';

bool _faceModelNoticeRegistered = false;

/// Adds [faceModelNotice] to Flutter's licence page (`showLicensePage`), once.
///
/// Flutter collects only a package's LICENSE file, and the model files are not
/// part of the package, so their notices are registered here, on the first
/// model load.
void registerFaceModelNotice() {
  if (_faceModelNoticeRegistered) return;
  _faceModelNoticeRegistered = true;
  LicenseRegistry.addLicense(
    () => Stream<LicenseEntry>.value(
      const LicenseEntryWithLineBreaks([
        'face_detection_tflite models',
      ], faceModelNotice),
    ),
  );
}
