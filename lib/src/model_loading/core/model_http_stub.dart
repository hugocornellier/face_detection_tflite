import 'model_http.dart';

/// No built-in fetcher on platforms with neither `dart:io` nor
/// `dart:js_interop`; no Flutter platform selects this file. Pass a
/// [ModelFetcher] instead.
ModelFetcher createPlatformFetcher(Duration timeout) => throw UnsupportedError(
  'No built-in model fetcher on this platform; pass a ModelFetcher.',
);
