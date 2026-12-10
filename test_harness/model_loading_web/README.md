# model_loading_web

Web test harness for face_detection_tflite's model loading. It bundles a single
model file (a real `download_models --models` run, which the example_web app,
bundling every file, cannot show), imports only the model-loading library and
checks, in a real browser, every mode and error that the native integration
test checks, plus that the default web hosts
(raw.githubusercontent.com and Hugging Face) send CORS headers.

```sh
dart run face_detection_tflite:download_models --models intel0095_float32.tflite
chromedriver --port=4444 &
flutter drive --profile --driver=test_driver/integration_test.dart \
  --target=integration_test/model_loading_web_test.dart \
  -d web-server --browser-name=chrome
```

It is excluded from the published package (.pubignore).
