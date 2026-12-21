part of 'native/face_native_lib.dart';

/// A complete face detection and analysis system using TensorFlow Lite models.
///
/// This class orchestrates four TensorFlow Lite models to provide comprehensive
/// facial analysis:
/// - Face detection with 6 keypoints (eyes, nose, mouth, tragions)
/// - 468-point face mesh for detailed facial geometry
/// - Iris landmark detection with 76 points per eye (71 eye mesh + 5 iris keypoints)
/// - Face embedding for identity vectors (256-dimensional)
///
/// All inference runs in a background isolate, ensuring the UI thread is never
/// blocked during detection.
///
/// ## Usage
///
/// ```dart
/// // One-step construction
/// final detector = await FaceDetector.create();
///
/// // Or two-step, if you need to configure between construction and init
/// final detector = FaceDetector();
/// await detector.initialize();
///
/// // Detect faces with full mesh and iris tracking
/// final faces = await detector.detectFacesFromBytes(
///   imageBytes,
///   mode: FaceDetectionMode.full,
/// );
///
/// // Clean up when done
/// await detector.dispose();
/// ```
///
/// ## Detection Modes
///
/// - [FaceDetectionMode.fast]: Basic detection with 6 keypoints only
/// - [FaceDetectionMode.standard]: Adds 468-point face mesh
/// - [FaceDetectionMode.full]: Adds iris tracking (default, most detailed)
///
/// ## Lifecycle
///
/// 1. Create instance with `FaceDetector()`
/// 2. Call [initialize] to load the detection model (the mesh, iris,
///    blendshape and embedding models load on the first call that needs
///    them)
/// 3. Check [isReady] to verify the detector is initialized
/// 4. Call [detectFacesFromBytes] to analyze images
/// 5. Call [dispose] when done to free resources
///
/// See also:
/// - [initialize] for model loading options
/// - [detectFacesFromBytes] for the main detection API
/// - [Face] for the structure of detection results
class FaceDetector {
  /// Cache-invalidation key for consumers that persist detection results.
  ///
  /// Bump this when detection output could change for the same input bytes -
  /// i.e. on model file swaps (retraining, new weights), NMS threshold
  /// changes, preprocessing changes, or postprocessing / coordinate-space
  /// changes. Do NOT bump for pure refactors, doc updates, API additions,
  /// or anything else that leaves inference output identical.
  ///
  /// Downstream caches should include this value in their lookup key so
  /// stored results are ignored after an upgrade that changes behavior.
  static const String modelVersion = '2.0.0';

  /// Creates a new face detector instance.
  ///
  /// The detector is not ready for use until you call [initialize].
  FaceDetector();

  /// Creates and initializes a face detector in one step.
  ///
  /// Convenience factory that combines [FaceDetector.new] and [initialize].
  /// Accepts the same parameters as [initialize].
  ///
  /// [models] says where the model files come from. Null uses
  /// [FaceModels.bundled]: the files the app bundled with
  /// `dart run face_detection_tflite:download_models`. Only the files this
  /// configuration needs ([modelFilesFor]) are loaded. A file that cannot be
  /// loaded throws a [FaceModelException].
  ///
  /// Example:
  /// ```dart
  /// final detector = await FaceDetector.create();
  ///
  /// // Equivalent to:
  /// final detector = FaceDetector();
  /// await detector.initialize();
  /// ```
  static Future<FaceDetector> create({
    FaceDetectionModel model = FaceDetectionModel.backCamera,
    PerformanceConfig performanceConfig = const PerformanceConfig(),
    int meshPoolSize = 3,
    bool withSegmentation = false,
    SegmentationConfig? segmentationConfig,
    bool useCompiledModel = false,
    Set<Accelerator> accelerators = const {Accelerator.gpu, Accelerator.cpu},
    Precision precision = Precision.fp32,
    double minScore = 0.0,
    double minFaceSize = 0.0,
    double minFacePresenceConfidence = kDefaultMinFacePresenceConfidence,
    bool enableTracking = false,
    int maxMissedFrames = kDefaultMaxMissedFrames,
    // Web-only knobs; accepted here for API parity but ignored on native.
    bool useLiteRt = false,
    String liteRtAccelerator = 'auto',
    FaceModels? models,
  }) async {
    final detector = FaceDetector();
    await detector.initialize(
      models: models,
      model: model,
      performanceConfig: performanceConfig,
      meshPoolSize: meshPoolSize,
      withSegmentation: withSegmentation,
      segmentationConfig: segmentationConfig,
      useCompiledModel: useCompiledModel,
      accelerators: accelerators,
      precision: precision,
      minScore: minScore,
      minFaceSize: minFaceSize,
      minFacePresenceConfidence: minFacePresenceConfidence,
      enableTracking: enableTracking,
      maxMissedFrames: maxMissedFrames,
    );
    return detector;
  }

  _FaceDetectorWorker? _worker;
  IsolateRpcClient? _segmentationRpc;
  FaceModels _models = FaceModels.bundled();
  Future<void>? _meshLoad;
  Future<void>? _fullLoad;
  Future<void>? _embeddingLoad;
  bool _meshLoaded = false;
  bool _fullLoaded = false;
  bool _embeddingLoaded = false;
  bool _segmentationInitialized = false;
  bool _useCompiledModel = false;
  Set<Accelerator> _accelerators = const {Accelerator.gpu, Accelerator.cpu};
  Precision _precision = Precision.fp32;
  double _minScore = 0.0;
  double _minFaceSize = 0.0;
  double _minFacePresenceConfidence = kDefaultMinFacePresenceConfidence;
  final TemporalTrackingController _tracking = TemporalTrackingController();

  /// Minimum detection confidence (0.0 to 1.0) a face must have to be returned.
  ///
  /// Configured via [create]/[initialize]. Defaults to 0.0 (no additional
  /// filtering). Because the detector already discards candidates below its
  /// internal confidence floor (0.5), values at or below that floor have no
  /// effect; only values above it tighten the results further.
  double get minScore => _minScore;

  /// Minimum face size a detection must have to be returned, expressed as face
  /// width divided by image width (0.0 to 1.0), matching Google ML Kit's
  /// `minFaceSize`.
  ///
  /// Configured via [create]/[initialize]. Defaults to 0.0 (no filtering).
  double get minFaceSize => _minFaceSize;

  /// Minimum face-presence confidence (0.0 to 1.0) a face must have to be
  /// returned, gating the mesh model's "face flag" output ([Face.meshScore]).
  ///
  /// This is MediaPipe's `min_face_presence_confidence`, the second-stage check
  /// that rejects first-stage detections the landmark model does not confirm as
  /// a face (a common source of false positives such as a hand or palm).
  /// Configured via [create]/[initialize]. Defaults to
  /// [kDefaultMinFacePresenceConfidence] (0.5), matching MediaPipe. Only
  /// applies in `standard`/`full` modes, where a mesh (and thus a presence
  /// score) is computed; in `fast` mode there is no mesh, so it has no effect.
  /// Pass 0.0 to disable.
  double get minFacePresenceConfidence => _minFacePresenceConfidence;

  /// Applies the configured [minScore]/[minFaceSize]/[minFacePresenceConfidence]
  /// gates to [faces].
  List<Face> _applyGates(List<Face> faces) => applyFaceGates(
    faces,
    minScore: _minScore,
    minFaceSize: _minFaceSize,
    minFacePresenceConfidence: _minFacePresenceConfidence,
  );

  /// Whether temporal IDs are assigned to faces across sequential calls.
  bool get isTrackingEnabled => _tracking.isEnabled;

  /// Processed frames a tracked face may go undetected before its
  /// `Face.trackingId` is retired.
  ///
  /// Configured via [create]/[initialize]. Defaults to
  /// [kDefaultMaxMissedFrames] (3). Only meaningful while tracking is enabled.
  int get maxMissedFrames => _tracking.maxMissedFrames;

  /// Clears all temporal face associations and restarts ID allocation.
  ///
  /// Call this when switching cameras, video files, or otherwise changing to
  /// an unrelated image sequence. Tracking is geometric and short-lived; it
  /// is not face recognition.
  void resetTracking() => _tracking.reset();

  Future<T> _runTrackingSequenced<T>(
    Future<T> Function() operation,
    T Function(T value) attachTracking,
  ) => _tracking.run(operation, attachTracking);

  Future<List<Face>> _runTrackedDetection(
    Future<List<Face>> Function() operation,
  ) => _runTrackingSequenced<List<Face>>(operation, _tracking.attachFaces);

  Future<DetectionWithSegmentationResult> _runTrackedCombinedDetection(
    Future<DetectionWithSegmentationResult> Function() operation,
  ) => _runTrackingSequenced<DetectionWithSegmentationResult>(
    operation,
    (DetectionWithSegmentationResult result) => DetectionWithSegmentationResult(
      faces: _tracking.attachFaces(result.faces),
      segmentationMask: result.segmentationMask,
      detectionTimeMs: result.detectionTimeMs,
      segmentationTimeMs: result.segmentationTimeMs,
    ),
  );

  /// Returns true once [initialize] has loaded the detection model.
  ///
  /// The mesh, iris and blendshape models load on the first `standard` or
  /// `full` detection, and the embedding model on the first embedding call.
  bool get isReady => _worker?.isReady ?? false;

  /// Returns true once the embedding model is loaded.
  ///
  /// The embedding model loads on the first embedding call (for example
  /// [getFaceEmbedding]), so this is false until then.
  bool get isEmbeddingReady => isReady && _embeddingLoaded;

  /// The model files a detector with these options loads. Pass the list as
  /// `allowedModels` to [FaceModels.download] or
  /// [FaceModels.bundledThenDownload] to allow nothing else, or bundle only
  /// these files.
  ///
  /// [mode] is the most detailed [FaceDetectionMode] the app uses: `fast`
  /// needs the detection model only, `standard` adds the face mesh, `full`
  /// adds the iris and blendshape models. [withEmbedding] adds the face
  /// embedding model (native platforms only).
  static List<String> modelFilesFor({
    FaceDetectionModel model = FaceDetectionModel.backCamera,
    FaceDetectionMode mode = FaceDetectionMode.full,
    bool withSegmentation = false,
    SegmentationModel segmentationModel = SegmentationModel.general,
    bool withEmbedding = false,
  }) => faceModelFilesFor(
    model: model,
    mode: mode,
    withSegmentation: withSegmentation,
    segmentationModel: segmentationModel,
    withEmbedding: withEmbedding,
  );

  /// Loads the models [mode] needs that are not loaded yet. Concurrent calls
  /// share one load; a failed load is retried by the next call.
  Future<void> _ensureMode(FaceDetectionMode mode) async {
    if (mode == FaceDetectionMode.fast) return;
    if (!_meshLoaded) {
      final Future<void> load = _meshLoad ??= _loadModels(<String>[
        kFaceLandmarkModel,
      ], () => _meshLoaded = true);
      try {
        await load;
      } catch (_) {
        if (identical(_meshLoad, load)) _meshLoad = null;
        rethrow;
      }
    }
    if (mode == FaceDetectionMode.full && !_fullLoaded) {
      final Future<void> load = _fullLoad ??= _loadModels(<String>[
        kIrisLandmarkModel,
        kFaceBlendshapesModel,
      ], () => _fullLoaded = true);
      try {
        await load;
      } catch (_) {
        if (identical(_fullLoad, load)) _fullLoad = null;
        rethrow;
      }
    }
  }

  /// Loads the embedding model if it is not loaded yet. Concurrent calls
  /// share one load; a failed load is retried by the next call.
  Future<void> _ensureEmbedding() async {
    if (_embeddingLoaded) return;
    final Future<void> load = _embeddingLoad ??= _loadModels(<String>[
      kEmbeddingModel,
    ], () => _embeddingLoaded = true);
    try {
      await load;
    } catch (_) {
      if (identical(_embeddingLoad, load)) _embeddingLoad = null;
      rethrow;
    }
  }

  /// Reads [files] from the model source on this isolate and builds them in
  /// the detection isolate, then calls [onLoaded].
  Future<void> _loadModels(List<String> files, void Function() onLoaded) async {
    final _FaceDetectorWorker? worker = _worker;
    if (worker == null) {
      throw StateError(
        'FaceDetector not initialized. Call initialize() before using.',
      );
    }
    final List<Uint8List> bytes = await Future.wait(files.map(_models.load));
    final Map<String, dynamic> fields = <String, dynamic>{};
    for (int i = 0; i < files.length; i++) {
      fields[files[i]] = TransferableTypedData.fromList([bytes[i]]);
    }
    await worker.sendRequest<Object?>('loadModels', fields);
    // A dispose() during the load leaves nothing to mark as loaded.
    if (identical(_worker, worker)) onLoaded();
  }

  /// Returns true if the segmentation model is loaded and ready.
  bool get isSegmentationReady => _segmentationInitialized;

  /// Loads the face detection model (and the segmentation model with
  /// [withSegmentation]) and prepares it for inference in a background
  /// isolate. The face mesh, iris and blendshape models load on the first
  /// `standard` or `full` detection, and the embedding model on the first
  /// embedding call.
  ///
  /// This must be called before running any detections.
  /// Calling [initialize] twice without [dispose] throws [StateError].
  ///
  /// [models] says where the model files come from. Null uses
  /// [FaceModels.bundled]: the files the app bundled with
  /// `dart run face_detection_tflite:download_models`. Only the files this
  /// configuration needs ([modelFilesFor]) are loaded. A file that cannot be
  /// loaded throws a [FaceModelException].
  ///
  /// The [model] argument specifies which detection model variant to load
  /// (for example, `FaceDetectionModel.backCamera`).
  ///
  /// The [meshPoolSize] parameter controls how many face mesh model instances
  /// to create for parallel processing. Default is 3, which allows up to 3 faces
  /// to have their meshes computed in parallel. Increase for better multi-face
  /// performance (at the cost of ~7-10MB memory per additional instance).
  ///
  /// The [performanceConfig] parameter controls classic Interpreter hardware
  /// acceleration delegates when [useCompiledModel] is false.
  ///
  /// The [withSegmentation] flag initializes the segmentation model at the same
  /// time, avoiding an extra model-load step later. Pass [segmentationConfig]
  /// to customize segmentation behaviour.
  ///
  /// The [useCompiledModel] flag opts into the LiteRT CompiledModel engine for
  /// the face detection, mesh, iris, embedding, and segmentation models (GPU
  /// with CPU fallback, async dispatch). It defaults to false, which uses the
  /// classic Interpreter. Use [accelerators] and [precision] to control the
  /// CompiledModel backend. If a segmentation model fails to compile on the
  /// current platform's LiteRT runtime, the segmentation isolate falls back to
  /// the Interpreter and prints a debug message.
  ///
  /// The [minScore], [minFaceSize] and [minFacePresenceConfidence] parameters
  /// gate which detections are returned. [minScore] drops faces below a
  /// confidence threshold; note the detector already applies an internal floor
  /// of 0.5, so only values above 0.5 tighten results further. [minFaceSize]
  /// drops faces whose width, as a fraction of the image width, is below the
  /// threshold (matching Google ML Kit's `minFaceSize`); both default to 0.0
  /// (no filtering). [minFacePresenceConfidence] drops faces whose mesh
  /// "face flag" ([Face.meshScore]) is below the threshold, matching MediaPipe's
  /// `min_face_presence_confidence`; it defaults to
  /// [kDefaultMinFacePresenceConfidence] (0.5) and only applies in
  /// `standard`/`full` modes (there is no mesh in `fast` mode). All three must
  /// be in the inclusive range `[0.0, 1.0]`, or [ArgumentError] is thrown.
  /// [minScore]/[minFaceSize] failures are dropped right after the detector
  /// stage, before the per-face mesh, iris and blendshape stages run;
  /// [minFacePresenceConfidence] failures are dropped right after the mesh
  /// stage, before iris and blendshape run, so in every case the gates also
  /// skip the corresponding per-face landmark cost.
  ///
  /// Set [enableTracking] to true to assign a stable `Face.trackingId` across
  /// sequential frames. Tracking-enabled detection calls are processed in
  /// invocation order. IDs survive brief detector dropouts and can be cleared
  /// with [resetTracking]. Tracking uses box motion, not face recognition.
  ///
  /// [maxMissedFrames] sets how many processed frames a face may go undetected
  /// before its ID is retired, defaulting to [kDefaultMaxMissedFrames] (3).
  /// It counts frames the detector actually ran, not wall-clock time and not
  /// camera frames dropped before they reached the detector, so raise it when
  /// frames are processed far apart. Negative values throw [ArgumentError].
  /// Only meaningful when [enableTracking] is true.
  ///
  /// Example:
  /// ```dart
  /// // Default: classic Interpreter.
  /// final detector = FaceDetector();
  /// await detector.initialize();
  ///
  /// // Opt into LiteRT CompiledModel (GPU with CPU fallback).
  /// await detector.initialize(useCompiledModel: true);
  ///
  /// // CompiledModel, CPU only.
  /// await detector.initialize(
  ///   useCompiledModel: true,
  ///   accelerators: {Accelerator.cpu},
  /// );
  ///
  /// // Include segmentation from the start
  /// await detector.initialize(withSegmentation: true);
  /// ```
  Future<void> initialize({
    FaceDetectionModel model = FaceDetectionModel.backCamera,
    PerformanceConfig performanceConfig = const PerformanceConfig(),
    int meshPoolSize = 3,
    bool withSegmentation = false,
    SegmentationConfig? segmentationConfig,
    bool useCompiledModel = false,
    Set<Accelerator> accelerators = const {Accelerator.gpu, Accelerator.cpu},
    Precision precision = Precision.fp32,
    double minScore = 0.0,
    double minFaceSize = 0.0,
    double minFacePresenceConfidence = kDefaultMinFacePresenceConfidence,
    bool enableTracking = false,
    int maxMissedFrames = kDefaultMaxMissedFrames,
    // Web-only knobs; accepted here for API parity but ignored on native.
    bool useLiteRt = false,
    String liteRtAccelerator = 'auto',
    FaceModels? models,
  }) async {
    if (isReady) {
      throw StateError('FaceDetector already initialized');
    }
    // Validate gates before loading any model so bad configuration fails fast.
    // Ordered after the isReady check so a double-initialize still throws the
    // documented StateError regardless of the argument values.
    validateFaceGates(
      minScore: minScore,
      minFaceSize: minFaceSize,
      minFacePresenceConfidence: minFacePresenceConfidence,
    );
    validateTrackingConfig(maxMissedFrames: maxMissedFrames);
    _useCompiledModel = useCompiledModel;
    _accelerators = accelerators;
    _precision = precision;
    _minScore = minScore;
    _minFaceSize = minFaceSize;
    _minFacePresenceConfidence = minFacePresenceConfidence;
    _tracking.configure(
      enabled: enableTracking,
      maxMissedFrames: maxMissedFrames,
    );

    registerFaceModelNotice();
    final FaceModels provider = models ?? FaceModels.bundled();
    final worker = _FaceDetectorWorker();
    IsolateRpcClient? segmentationRpc;

    try {
      final List<Uint8List> results = await Future.wait(<Future<Uint8List>>[
        provider.load(faceDetectionModelFile(model)),
        if (withSegmentation)
          provider.load(
            segmentationModelFile(
              segmentationConfig?.model ?? SegmentationModel.general,
            ),
          ),
      ]);

      await worker.initialize(
        faceDetectionBytes: results[0],
        model: model,
        performanceConfig: performanceConfig,
        meshPoolSize: meshPoolSize,
        useCompiledModel: useCompiledModel,
        accelerators: accelerators,
        precision: precision,
        minScore: minScore,
        minFaceSize: minFaceSize,
        minFacePresenceConfidence: minFacePresenceConfidence,
      );

      if (withSegmentation) {
        final segBytes = results[1];
        final config = segmentationConfig ?? SegmentationConfig.safe;
        segmentationRpc = IsolateRpcClient();
        await _spawnSegmentationIsolate(
          rpc: segmentationRpc,
          modelBytes: segBytes,
          config: config,
        );
        _segmentationInitialized = true;
      }

      _models = provider;
      _worker = worker;
      _segmentationRpc = segmentationRpc;
    } catch (e) {
      await segmentationRpc?.disposeGracefully(disposeOp: 'dispose');
      if (worker.isReady) {
        // Graceful: let the detection isolate free its native models instead of
        // being force-killed mid-cleanup (the init-failure path leaked them).
        await worker.disposeGracefully();
      }
      _segmentationInitialized = false;
      rethrow;
    }
  }

  /// Initializes the optional segmentation model.
  ///
  /// Call this after [initialize] to enable segmentation features.
  /// Does nothing if segmentation is already initialized.
  ///
  /// [config]: Segmentation configuration. If null, uses [SegmentationConfig.safe].
  ///
  /// [models] says where the model file comes from; null uses the source
  /// given to [initialize]. A file that cannot be loaded throws a
  /// [FaceModelException].
  ///
  /// Throws [SegmentationException] on model load failure.
  ///
  /// Example:
  /// ```dart
  /// final detector = FaceDetector();
  /// await detector.initialize();
  /// await detector.initializeSegmentation();
  ///
  /// final mask = await detector.getSegmentationMask(imageBytes);
  /// ```
  Future<void> initializeSegmentation({
    SegmentationConfig? config,
    Set<Accelerator>? accelerators,
    Precision? precision,
    FaceModels? models,
  }) async {
    _requireReady();
    if (_segmentationInitialized) return;
    if (accelerators != null) _accelerators = accelerators;
    if (precision != null) _precision = precision;
    final effectiveConfig = config ?? SegmentationConfig.safe;
    final segModelFile = segmentationModelFile(effectiveConfig.model);
    final segmentationRpc = IsolateRpcClient();
    registerFaceModelNotice();
    final Uint8List data = await (models ?? _models).load(segModelFile);
    try {
      await _spawnSegmentationIsolate(
        rpc: segmentationRpc,
        modelBytes: data,
        config: effectiveConfig,
      );
      _segmentationRpc = segmentationRpc;
      _segmentationInitialized = true;
    } catch (_) {
      await segmentationRpc.disposeGracefully(disposeOp: 'dispose');
      rethrow;
    }
  }

  /// Detects faces in encoded image bytes and returns detailed results.
  ///
  /// The [imageBytes] parameter should contain encoded image data (JPEG, PNG, etc.).
  /// For pre-decoded [cv.Mat] input, use [detectFacesFromMat] instead.
  ///
  /// The [mode] parameter controls which features are computed:
  /// - [FaceDetectionMode.fast]: Only detection and landmarks
  /// - [FaceDetectionMode.standard]: Adds 468-point face mesh
  /// - [FaceDetectionMode.full]: Adds iris tracking (152 points: 76 per eye)
  ///
  /// Returns a [List] of [Face] objects, one per detected face.
  ///
  /// Throws [StateError] if [initialize] has not been called successfully.
  /// Throws [FormatException] if the image bytes cannot be decoded.
  Future<List<Face>> detectFacesFromBytes(
    Uint8List imageBytes, {
    FaceDetectionMode mode = FaceDetectionMode.full,
  }) async {
    _requireReady();
    return _runTrackedDetection(
      () => _detectFacesFromBytesUntracked(imageBytes, mode),
    );
  }

  Future<List<Face>> _detectFacesFromBytesUntracked(
    Uint8List imageBytes,
    FaceDetectionMode mode,
  ) async {
    await _ensureMode(mode);
    final List<dynamic> result;
    try {
      result = await _sendDetectionRequest<List<dynamic>>('detect', {
        'bytes': TransferableTypedData.fromList([imageBytes]),
        'mode': mode.name,
      });
    } catch (e) {
      rethrowOrFormatException(e, imageBytes);
    }
    return _applyGates(_deserializeFacesFast(result));
  }

  /// Deprecated alias for [detectFacesFromBytes].
  ///
  /// Renamed for clarity: the input is encoded image bytes (JPEG/PNG/...),
  /// as opposed to the raw pixel bytes taken by [detectFacesFromMatBytes].
  @Deprecated(
    'Use detectFacesFromBytes instead. Will be removed in a future release.',
  )
  Future<List<Face>> detectFaces(
    Uint8List imageBytes, {
    FaceDetectionMode mode = FaceDetectionMode.full,
  }) => detectFacesFromBytes(imageBytes, mode: mode);

  /// Detects faces directly from a live `<video>` element. Web-only.
  ///
  /// Native platforms throw [UnsupportedError]. Provided here for API parity
  /// so cross-platform code can compile against either build.
  Future<List<Face>> detectFacesFromVideo(
    Object video, {
    FaceDetectionMode mode = FaceDetectionMode.full,
  }) {
    throw UnsupportedError(
      'detectFacesFromVideo is web-only. On native, use detectFacesFromCameraImage.',
    );
  }

  /// Runs segmentation on a live `<video>` frame. Web-only.
  Future<SegmentationMask> getSegmentationMaskFromVideo(Object video) {
    throw UnsupportedError('getSegmentationMaskFromVideo is web-only.');
  }

  /// Detects faces in an image file at [path].
  ///
  /// Convenience wrapper that reads the file and calls [detectFacesFromBytes].
  /// Not available on Flutter Web (uses `dart:io`).
  ///
  /// Throws [StateError] if [initialize] has not been called successfully.
  /// Throws [FileSystemException] if the file cannot be read.
  /// Throws [FormatException] if the image cannot be decoded.
  Future<List<Face>> detectFacesFromFilepath(
    String path, {
    FaceDetectionMode mode = FaceDetectionMode.full,
  }) async {
    return _runTrackedDetection(() async {
      final bytes = await File(path).readAsBytes();
      // Preserve the previous error ordering: filepath I/O happens before the
      // detector readiness check performed by detectFacesFromBytes.
      _requireReady();
      return _detectFacesFromBytesUntracked(bytes, mode);
    });
  }

  /// Detects faces in a pre-decoded [cv.Mat] image.
  ///
  /// The Mat is NOT disposed by this method - caller is responsible for disposal.
  ///
  /// Throws [StateError] if [initialize] has not been called successfully.
  Future<List<Face>> detectFacesFromMat(
    cv.Mat image, {
    FaceDetectionMode mode = FaceDetectionMode.full,
  }) {
    _requireReady();
    final f = _extractMatFields(image);
    return detectFacesFromMatBytes(
      f.data,
      width: f.width,
      height: f.height,
      matType: f.matType,
      mode: mode,
    );
  }

  /// Detects faces from raw pixel bytes without constructing a [cv.Mat] first.
  ///
  /// This avoids the overhead of building a Mat on the calling thread -
  /// the bytes are transferred via zero-copy [TransferableTypedData] and the
  /// Mat is reconstructed inside the background isolate.
  ///
  /// Parameters:
  /// - [bytes]: Raw pixel data (e.g. BGR, BGRA)
  /// - [width]: Image width in pixels
  /// - [height]: Image height in pixels
  /// - [matType]: OpenCV MatType value (default: CV_8UC3 = 16 for BGR)
  /// - [mode]: Detection mode controlling which features to compute
  ///
  /// Throws [StateError] if [initialize] has not been called successfully.
  Future<List<Face>> detectFacesFromMatBytes(
    Uint8List bytes, {
    required int width,
    required int height,
    int matType = 16,
    FaceDetectionMode mode = FaceDetectionMode.full,
  }) async {
    _requireReady();
    return _runTrackedDetection(() async {
      await _ensureMode(mode);
      final List<dynamic> result = await _sendDetectionRequest<List<dynamic>>(
        'detectMat',
        {
          'bytes': TransferableTypedData.fromList([bytes]),
          'width': width,
          'height': height,
          'matType': matType,
          'mode': mode.name,
        },
      );
      return _applyGates(_deserializeFacesFast(result));
    });
  }

  /// Detects faces directly from a [CameraFrame] produced by
  /// [prepareCameraFrame].
  ///
  /// The frame's YUV→BGR colour conversion and any optional rotation happen
  /// inside the detection isolate, not on the calling thread. Use this from a
  /// `CameraController.startImageStream` callback to keep the UI thread free
  /// of OpenCV work.
  ///
  /// Throws [StateError] if [initialize] has not been called successfully.
  Future<List<Face>> detectFacesFromCameraFrame(
    CameraFrame frame, {
    FaceDetectionMode mode = FaceDetectionMode.full,
    int? maxDim,
  }) async {
    _requireReady();
    return _runTrackedDetection(() async {
      await _ensureMode(mode);
      final List<dynamic> result = await _sendDetectionRequest<List<dynamic>>(
        'detectCameraFrame',
        _cameraFrameFields(frame, {'mode': mode.name, 'maxDim': maxDim}),
      );
      return _applyGates(_deserializeFacesFast(result));
    });
  }

  /// One-call wrapper for live camera streams: takes a `CameraImage`-shaped
  /// object directly (any object exposing `width`, `height`, and `planes` with
  /// `bytes` / `bytesPerRow` / `bytesPerPixel`) and runs YUV packing, colour
  /// conversion, rotation, and downscale in the detection isolate - all off
  /// the UI thread.
  ///
  /// Returns an empty list (not an error) when the plane shape can't be
  /// decoded. Throws at runtime if [cameraImage] doesn't expose the expected
  /// shape.
  ///
  /// [isBgra] selects BGRA vs. RGBA for the desktop single-plane path; ignored
  /// for YUV input (Android/iOS). When omitted, the byte order is read from the
  /// frame's `format.raw`: `'BGRA'` (camera_desktop 2.x and 3.x on every
  /// desktop platform) or 1111970369 (camera_avfoundation on iOS) selects
  /// BGRA, and `'RGBA'` (camera_desktop 1.x on Linux and Windows) or
  /// `'rgba8888'` (camera_web) selects RGBA. Any other value falls back to
  /// BGRA on macOS and RGBA elsewhere. Only pass this explicitly if you are
  /// using a non-standard camera plugin that delivers a different format.
  ///
  /// Throws [StateError] if [initialize] has not been called successfully.
  Future<List<Face>> detectFacesFromCameraImage(
    Object cameraImage, {
    FaceDetectionMode mode = FaceDetectionMode.full,
    CameraFrameRotation? rotation,
    bool? isBgra,
    int? maxDim,
  }) async {
    _requireReady();
    final frame = prepareCameraFrameFromImage(
      cameraImage,
      rotation: rotation,
      isBgra: isBgra,
    );
    if (frame == null) return const <Face>[];
    return detectFacesFromCameraFrame(frame, mode: mode, maxDim: maxDim);
  }

  /// Generates a face embedding (identity vector) for a detected face.
  ///
  /// The [face] parameter should be a face detection result from [detectFacesFromBytes].
  ///
  /// The [imageBytes] parameter should contain the encoded image data.
  /// For pre-decoded [cv.Mat] input, use [getFaceEmbeddingFromMat] instead.
  ///
  /// Returns a [Float32List] containing the L2-normalized embedding vector.
  ///
  /// Example:
  /// ```dart
  /// final faces = await detector.detectFacesFromBytes(imageBytes);
  /// final embedding = await detector.getFaceEmbedding(faces.first, imageBytes);
  ///
  /// final similarity = FaceDetector.compareFaces(embedding, referenceEmbedding);
  /// if (similarity > 0.34) print('Same person!');
  /// ```
  ///
  /// The first embedding call loads the embedding model.
  Future<Float32List> getFaceEmbedding(Face face, Uint8List imageBytes) async {
    _requireReady();
    final Float64List landmarks = _embeddingLandmarksPayload(face);
    await _ensureEmbedding();
    final Object? result = await _sendDetectionRequest<Object?>('embedding', {
      'bytes': TransferableTypedData.fromList([imageBytes]),
      'landmarks': landmarks,
    });
    return result as Float32List;
  }

  /// Packs the landmark points the embedding alignment uses for the RPC:
  /// left eye, right eye, nose tip and mouth centre, as eight doubles
  /// (x, y each). A missing nose tip or mouth is sent as NaN, and the
  /// alignment then falls back to the two eyes.
  ///
  /// The alignment consumes only these points (eyes iris-refined when the
  /// face has iris data, exactly what `face.landmarks` reports), so sending
  /// eight doubles avoids serializing the full face, mesh and iris included,
  /// across the isolate boundary.
  ///
  /// Throws [StateError] when the face has no eye landmarks.
  static Float64List _embeddingLandmarksPayload(Face face) {
    final landmarks = face.landmarks;
    final leftEye = landmarks.leftEye;
    final rightEye = landmarks.rightEye;
    if (leftEye == null || rightEye == null) {
      throw StateError('Face must have left and right eye landmarks');
    }
    final noseTip = landmarks.noseTip;
    final mouth = landmarks.mouth;
    return Float64List.fromList([
      leftEye.x,
      leftEye.y,
      rightEye.x,
      rightEye.y,
      noseTip?.x ?? double.nan,
      noseTip?.y ?? double.nan,
      mouth?.x ?? double.nan,
      mouth?.y ?? double.nan,
    ]);
  }

  /// Generates a face embedding from an image file at [path].
  ///
  /// Convenience wrapper that reads the file and calls [getFaceEmbedding].
  /// Not available on Flutter Web (uses `dart:io`).
  Future<Float32List> getFaceEmbeddingFromFilepath(
    Face face,
    String path,
  ) async {
    final bytes = await File(path).readAsBytes();
    return getFaceEmbedding(face, bytes);
  }

  /// Generates a face embedding from raw pixel bytes without constructing a [cv.Mat].
  ///
  /// Mirrors [detectFacesFromMatBytes] - use this when you already have decoded
  /// pixel data to avoid the overhead of building a Mat on the calling thread.
  ///
  /// Parameters:
  /// - [bytes]: Raw pixel data (e.g. BGR, BGRA)
  /// - [width]: Image width in pixels
  /// - [height]: Image height in pixels
  /// - [matType]: OpenCV MatType value (default: CV_8UC3 = 16 for BGR)
  Future<Float32List> getFaceEmbeddingFromMatBytes(
    Face face,
    Uint8List bytes, {
    required int width,
    required int height,
    int matType = 16,
  }) async {
    _requireReady();
    final Float64List landmarks = _embeddingLandmarksPayload(face);
    await _ensureEmbedding();
    final Object? result = await _sendDetectionRequest<Object?>(
      'embeddingMat',
      {
        'bytes': TransferableTypedData.fromList([bytes]),
        'width': width,
        'height': height,
        'matType': matType,
        'landmarks': landmarks,
      },
    );
    return result as Float32List;
  }

  /// Generates a face embedding from a pre-decoded [cv.Mat] image.
  ///
  /// The Mat is NOT disposed by this method - caller is responsible for disposal.
  ///
  /// Example:
  /// ```dart
  /// final mat = cv.imdecode(imageBytes, cv.IMREAD_COLOR);
  /// final faces = await detector.detectFacesFromMat(mat);
  /// final embedding = await detector.getFaceEmbeddingFromMat(faces.first, mat);
  /// mat.dispose();
  /// ```
  Future<Float32List> getFaceEmbeddingFromMat(Face face, cv.Mat image) {
    _requireReady();
    final f = _extractMatFields(image);
    return getFaceEmbeddingFromMatBytes(
      face,
      f.data,
      width: f.width,
      height: f.height,
      matType: f.matType,
    );
  }

  /// Generates face embeddings for multiple detected faces.
  ///
  /// More efficient than calling [getFaceEmbedding] multiple times because it
  /// decodes the image only once in the isolate.
  ///
  /// Returns a list of [Float32List] embeddings in the same order as [faces].
  /// Faces that fail to produce embeddings will have null entries.
  Future<List<Float32List?>> getFaceEmbeddings(
    List<Face> faces,
    Uint8List imageBytes,
  ) async {
    _requireReady();
    // Eight doubles per face. A face whose eye landmarks are unavailable is
    // marked with a NaN block and comes back as a null entry.
    final Float64List landmarks = Float64List(faces.length * 8);
    for (int i = 0; i < faces.length; i++) {
      try {
        landmarks.setRange(
          i * 8,
          i * 8 + 8,
          _embeddingLandmarksPayload(faces[i]),
        );
      } catch (_) {
        // Preserve the batch API's per-face failure contract for malformed
        // caller-constructed Face objects as well as missing image metadata.
        landmarks.fillRange(i * 8, i * 8 + 8, double.nan);
      }
    }
    await _ensureEmbedding();
    final List<dynamic> result = await _sendDetectionRequest<List<dynamic>>(
      'embeddings',
      {
        'bytes': TransferableTypedData.fromList([imageBytes]),
        'landmarks': landmarks,
      },
    );
    return result.map((dynamic item) => item as Float32List?).toList();
  }

  /// Compares two face embeddings and returns a cosine similarity score.
  ///
  /// Result ranges from -1 (completely different) to 1 (identical).
  ///
  /// Thresholds for this package's embeddings (measured on LFW and AgeDB-30):
  /// - > 0.34: same person, with about 1 false match in 1,000
  ///   different-person pairs on LFW (FAR 1e-3). A good default.
  /// - > 0.27 (LFW) or > 0.22 (AgeDB-30, large age gaps): the thresholds with
  ///   the best overall accuracy, at the cost of more false matches.
  ///
  /// Embeddings from 6.x (192 values) cannot be compared with these.
  static double compareFaces(Float32List a, Float32List b) =>
      FaceEmbedding.cosineSimilarity(a, b);

  /// Computes the Euclidean distance between two face embeddings.
  ///
  /// Lower distance means more similar faces.
  ///
  /// For L2-normalized embeddings the distance is `sqrt(2 - 2 * cosine)`,
  /// so the [compareFaces] thresholds 0.34, 0.27 and 0.22 correspond to
  /// distances below 1.15, 1.21 and 1.25.
  static double faceDistance(Float32List a, Float32List b) =>
      FaceEmbedding.euclideanDistance(a, b);

  /// Segments an image to separate foreground (people) from background.
  ///
  /// Returns a [SegmentationMask] with per-pixel probabilities indicating
  /// foreground vs background.
  ///
  /// Parameters:
  /// - [outputFormat]: Controls the output format for transfer efficiency
  ///   - [IsolateOutputFormat.float32]: Full precision mask (largest transfer)
  ///   - [IsolateOutputFormat.uint8]: 8-bit grayscale (4x smaller)
  ///   - [IsolateOutputFormat.binary]: Binary mask at threshold (smallest)
  /// - [binaryThreshold]: Threshold for binary output (default 0.5)
  ///
  /// Throws [StateError] if [initializeSegmentation] hasn't been called.
  /// Throws [SegmentationException] on inference failure.
  Future<SegmentationMask> getSegmentationMask(
    Uint8List imageBytes, {
    IsolateOutputFormat outputFormat = IsolateOutputFormat.float32,
    double binaryThreshold = 0.5,
  }) async {
    _requireReady();
    _requireSegmentationReady();
    final Map<String, dynamic> result =
        await _sendSegmentationRequest<Map<String, dynamic>>('segment', {
          'bytes': TransferableTypedData.fromList([imageBytes]),
          'outputFormat': outputFormat.index,
          'binaryThreshold': binaryThreshold,
        });
    return _deserializeMask(result);
  }

  /// Segments a pre-decoded [cv.Mat] image to separate foreground from background.
  ///
  /// The Mat is NOT disposed by this method - caller is responsible for disposal.
  ///
  /// Throws [StateError] if [initializeSegmentation] hasn't been called.
  /// Throws [SegmentationException] on inference failure.
  Future<SegmentationMask> getSegmentationMaskFromMat(
    cv.Mat image, {
    IsolateOutputFormat outputFormat = IsolateOutputFormat.float32,
    double binaryThreshold = 0.5,
  }) async {
    _requireReady();
    _requireSegmentationReady();
    final f = _extractMatFields(image);
    final Map<String, dynamic> result =
        await _sendSegmentationRequest<Map<String, dynamic>>('segmentMat', {
          'bytes': TransferableTypedData.fromList([f.data]),
          'width': f.width,
          'height': f.height,
          'matType': f.matType,
          'outputFormat': outputFormat.index,
          'binaryThreshold': binaryThreshold,
        });
    return _deserializeMask(result);
  }

  /// Detects faces and generates segmentation mask in parallel.
  ///
  /// Requires [initializeSegmentation] or `initialize(withSegmentation: true)`.
  ///
  /// Returns a [DetectionWithSegmentationResult] containing both faces and mask.
  ///
  /// Processing time is approximately `max(detectionTime, segmentationTime)`
  /// rather than their sum, typically 40-50% faster than sequential calls.
  Future<DetectionWithSegmentationResult> detectFacesWithSegmentation(
    Uint8List imageBytes, {
    FaceDetectionMode mode = FaceDetectionMode.full,
    IsolateOutputFormat outputFormat = IsolateOutputFormat.float32,
    double binaryThreshold = 0.5,
  }) {
    _requireReady();
    _requireSegmentationReady();
    return _runTrackedCombinedDetection(
      () => _detectAndSegmentImpl(
        detectOp: 'detect',
        detectFields: {
          'bytes': TransferableTypedData.fromList([imageBytes]),
          'mode': mode.name,
        },
        segmentOp: 'segment',
        segmentFields: {
          'bytes': TransferableTypedData.fromList([imageBytes]),
          'outputFormat': outputFormat.index,
          'binaryThreshold': binaryThreshold,
        },
      ),
    );
  }

  /// Detects faces and generates segmentation mask in parallel from a [cv.Mat].
  ///
  /// The original Mat is NOT disposed by this method.
  Future<DetectionWithSegmentationResult> detectFacesWithSegmentationFromMat(
    cv.Mat image, {
    FaceDetectionMode mode = FaceDetectionMode.full,
    IsolateOutputFormat outputFormat = IsolateOutputFormat.float32,
    double binaryThreshold = 0.5,
  }) {
    _requireReady();
    _requireSegmentationReady();
    final f = _extractMatFields(image);
    return _runTrackedCombinedDetection(
      () => _detectAndSegmentImpl(
        detectOp: 'detectMat',
        detectFields: {
          'bytes': TransferableTypedData.fromList([f.data]),
          'width': f.width,
          'height': f.height,
          'matType': f.matType,
          'mode': mode.name,
        },
        segmentOp: 'segmentMat',
        segmentFields: {
          'bytes': TransferableTypedData.fromList([f.data]),
          'width': f.width,
          'height': f.height,
          'matType': f.matType,
          'outputFormat': outputFormat.index,
          'binaryThreshold': binaryThreshold,
        },
      ),
    );
  }

  /// Segments a [CameraFrame] to separate foreground from background,
  /// deferring YUV→BGR colour conversion and rotation to the segmentation
  /// isolate.
  ///
  /// Throws [StateError] if [initializeSegmentation] hasn't been called.
  /// Throws [SegmentationException] on inference failure.
  Future<SegmentationMask> getSegmentationMaskFromCameraFrame(
    CameraFrame frame, {
    IsolateOutputFormat outputFormat = IsolateOutputFormat.float32,
    double binaryThreshold = 0.5,
    int? maxDim,
  }) async {
    _requireReady();
    _requireSegmentationReady();
    final Map<String, dynamic> result =
        await _sendSegmentationRequest<Map<String, dynamic>>(
          'segmentCameraFrame',
          _cameraFrameFields(frame, {
            'outputFormat': outputFormat.index,
            'binaryThreshold': binaryThreshold,
            'maxDim': maxDim,
          }),
        );
    return _deserializeMask(result);
  }

  /// Detects faces and generates a segmentation mask in parallel from a
  /// [CameraFrame], with all OpenCV work off the UI thread.
  ///
  /// The frame's bytes are transferred to both the detection and segmentation
  /// isolates; each does its own `cvtColor` + optional `rotate` before
  /// inference. Total wall time is still ~`max(detect, segment)` since the
  /// two run in parallel.
  Future<DetectionWithSegmentationResult>
  detectFacesWithSegmentationFromCameraFrame(
    CameraFrame frame, {
    FaceDetectionMode mode = FaceDetectionMode.full,
    IsolateOutputFormat outputFormat = IsolateOutputFormat.float32,
    double binaryThreshold = 0.5,
    int? maxDim,
  }) {
    _requireReady();
    _requireSegmentationReady();
    return _runTrackedCombinedDetection(
      () => _detectAndSegmentImpl(
        detectOp: 'detectCameraFrame',
        detectFields: _cameraFrameFields(frame, {
          'mode': mode.name,
          'maxDim': maxDim,
        }),
        segmentOp: 'segmentCameraFrame',
        segmentFields: _cameraFrameFields(frame, {
          'outputFormat': outputFormat.index,
          'binaryThreshold': binaryThreshold,
          'maxDim': maxDim,
        }),
      ),
    );
  }

  /// Extracts aligned eye regions of interest from face mesh landmarks.
  ///
  /// Uses specific mesh landmark points corresponding to the eye corners to
  /// compute aligned regions of interest (ROIs) for iris detection.
  ///
  /// Eye corner indices used:
  /// - Left eye: points 33 (inner corner) and 133 (outer corner)
  /// - Right eye: points 362 (inner corner) and 263 (outer corner)
  ///
  /// Returns a list of two [AlignedRoi] objects: `[left eye, right eye]`.
  List<AlignedRoi> eyeRoisFromMesh(List<Point> meshAbs) =>
      geom.eyeRoisFromMesh(meshAbs);

  /// Splits a concatenated list of mesh points into individual face meshes.
  ///
  /// If the list length is a multiple of 468, splits into sublists of 468 points.
  /// Otherwise returns the list unchanged (wrapped in a list).
  ///
  /// Example:
  /// ```dart
  /// // 936 points from 2 faces → [[face1 468 pts], [face2 468 pts]]
  /// final meshes = detector.splitMeshesIfConcatenated(allPoints);
  /// ```
  List<List<Point>> splitMeshesIfConcatenated(List<Point> meshPts) {
    if (meshPts.isEmpty) return const <List<Point>>[];
    if (meshPts.length % kMeshPoints != 0) return [meshPts];
    final int faces = meshPts.length ~/ kMeshPoints;
    return [
      for (int i = 0; i < faces; i++)
        meshPts.sublist(i * kMeshPoints, (i + 1) * kMeshPoints),
    ];
  }

  /// Releases all resources held by the detector.
  ///
  /// After calling dispose, you must call [initialize] again before
  /// running any detections.
  Future<void> dispose() async {
    // Flip ALL ready-state synchronously (before any await) so an un-awaited
    // dispose() immediately reports not-ready: a later call throws StateError
    // via the _require* guards instead of a null-check TypeError on a
    // half-torn-down handle, and a second dispose() is a no-op rather than
    // disposing the same worker twice.
    final segmentationRpc = _segmentationRpc;
    final worker = _worker;
    _segmentationRpc = null;
    _segmentationInitialized = false;
    _worker = null;
    _meshLoad = null;
    _fullLoad = null;
    _embeddingLoad = null;
    _meshLoaded = false;
    _fullLoaded = false;
    _embeddingLoaded = false;
    _tracking.configure(enabled: false);

    await segmentationRpc?.disposeGracefully(disposeOp: 'dispose');
    if (worker != null && worker.isReady) {
      // Graceful shutdown: await the isolate's dispose ack before force-killing
      // so it can free its native TFLite interpreters instead of being reaped
      // mid-cleanup by Isolate.kill(priority: immediate).
      await worker.disposeGracefully();
    }
  }

  void _requireReady() {
    if (!isReady) {
      throw StateError(
        'FaceDetector not initialized. Call initialize() before using.',
      );
    }
  }

  void _requireSegmentationReady() {
    if (!_segmentationInitialized) {
      throw StateError(
        'Segmentation not initialized. Call initializeSegmentation() or '
        'initialize(withSegmentation: true).',
      );
    }
  }

  Future<void> _spawnSegmentationIsolate({
    required IsolateRpcClient rpc,
    required Uint8List modelBytes,
    required SegmentationConfig config,
  }) async {
    final effectiveModel = config.model;
    rpc.isolate = await Isolate.spawn(
      _segmentationIsolateEntry,
      _SegmentationIsolateStartupData(
        sendPort: rpc.receivePort.sendPort,
        modelBytes: TransferableTypedData.fromList([modelBytes]),
        performanceModeName: config.performanceConfig.mode.name,
        numThreads: config.performanceConfig.numThreads,
        maxOutputSize: config.maxOutputSize,
        validateModel: config.validateModel,
        modelName: segmentationModelFile(effectiveModel),
        modelIndex: effectiveModel.index,
        useCompiledModel: _useCompiledModel,
        acceleratorIndices: _accelerators.map((a) => a.index).toList(),
        precisionIndex: _precision.index,
      ),
      debugName: 'FaceDetector.segmentation',
    );

    rpc.sendPort = await setupIsolateHandshake(
      receivePort: rpc.receivePort,
      onResponse: (msg) => rpc.handleResponse(msg),
      timeout: const Duration(seconds: 15),
      timeoutMessage: 'Segmentation isolate initialization timed out',
    );
  }

  Future<T> _sendDetectionRequest<T>(
    String operation,
    Map<String, dynamic> params,
  ) => _worker!.sendRequest<T>(operation, params);

  Future<T> _sendSegmentationRequest<T>(
    String operation,
    Map<String, dynamic> params,
  ) => _segmentationRpc!.sendRequest<T>(operation, params);

  static Float32List _packPoints(List<Point> points) {
    final buf = Float32List(points.length * 3);
    for (int i = 0; i < points.length; i++) {
      buf[i * 3] = points[i].x;
      buf[i * 3 + 1] = points[i].y;
      buf[i * 3 + 2] = points[i].z ?? 0.0;
    }
    return buf;
  }

  static List<Point> _unpackPoints(Float32List buf) {
    final n = buf.length ~/ 3;
    return List<Point>.generate(
      n,
      (i) => Point(buf[i * 3], buf[i * 3 + 1], buf[i * 3 + 2]),
    );
  }

  static Map<String, dynamic> _faceToFastMap(Face f) {
    final bb = f.detectionData.boundingBox;
    return {
      'xmin': bb.xmin,
      'ymin': bb.ymin,
      'xmax': bb.xmax,
      'ymax': bb.ymax,
      'score': f.detectionData.score,
      'kp': f.detectionData.keypointsXY,
      'imgW': f.originalSize.width,
      'imgH': f.originalSize.height,
      if (f.mesh != null)
        'mesh': TransferableTypedData.fromList([_packPoints(f.mesh!.points)]),
      if (f.mesh?.score != null) 'meshScore': f.mesh!.score,
      if (f.irisPoints.isNotEmpty)
        'iris': TransferableTypedData.fromList([_packPoints(f.irisPoints)]),
      // 52 floats (208 bytes) ride as a plain Float32List; too small to bother
      // with zero-copy TransferableTypedData.
      if (f.blendshapes != null)
        'blendshape': Float32List.fromList(f.blendshapes!.scores),
    };
  }

  static List<Face> _deserializeFacesFast(List<dynamic> result) {
    return result.map((raw) {
      final map = raw as Map;
      final imgW = (map['imgW'] as num).toDouble();
      final imgH = (map['imgH'] as num).toDouble();
      final imgSize = Size(imgW, imgH);
      final detection = Detection(
        boundingBox: RectF(
          (map['xmin'] as num).toDouble(),
          (map['ymin'] as num).toDouble(),
          (map['xmax'] as num).toDouble(),
          (map['ymax'] as num).toDouble(),
        ),
        score: (map['score'] as num).toDouble(),
        keypointsXY: (map['kp'] as List).cast<double>(),
        imageSize: imgSize,
      );
      FaceMesh? mesh;
      final meshTd = map['mesh'] as TransferableTypedData?;
      if (meshTd != null) {
        // Zero-copy: hand the transferred packed buffer straight to the mesh;
        // Point objects are only built if the caller actually reads them.
        mesh = FaceMesh.packed(
          meshTd.materialize().asFloat32List(),
          score: (map['meshScore'] as num?)?.toDouble(),
        );
      }
      List<Point> irisPoints = const [];
      final irisTd = map['iris'] as TransferableTypedData?;
      if (irisTd != null) {
        irisPoints = _unpackPoints(irisTd.materialize().asFloat32List());
      }
      final blendshapeRaw = map['blendshape'];
      final List<double>? blendshapeScores = blendshapeRaw is List<double>
          ? blendshapeRaw
          : (blendshapeRaw as List?)
                ?.map((e) => (e as num).toDouble())
                .toList();
      return Face(
        detection: detection,
        mesh: mesh,
        irises: irisPoints,
        blendshapeScores: blendshapeScores,
        originalSize: imgSize,
      );
    }).toList();
  }

  static Uint8List _extractBytes(dynamic message) =>
      (message['bytes'] as TransferableTypedData).materialize().asUint8List();

  static cv.Mat _matFromMessage(Map message, Uint8List bytes) {
    final int width = message['width'] as int;
    final int height = message['height'] as int;
    final int matTypeValue = message['matType'] as int;
    return matFromPackedBytes(height, width, cv.MatType(matTypeValue), bytes);
  }

  /// Builds the isolate-request field map for a [CameraFrame] payload, merged
  /// with any [extra] per-op fields (e.g. `mode`, `outputFormat`).
  Map<String, dynamic> _cameraFrameFields(
    CameraFrame frame,
    Map<String, dynamic> extra,
  ) => cameraFrameRpcFields(frame, extra);

  /// Decodes a [CameraFrame] message into a 3-channel BGR [cv.Mat]. Runs
  /// inside the detection / segmentation isolate - all OpenCV work happens off
  /// the UI thread.
  ///
  /// Op ordering is tuned to keep the big allocations tiny: for BGRA frames we
  /// resize and rotate on the 4-channel buffer and defer `cvtColor` to the end
  /// (so it converts the post-resize ~640px buffer, not full-res). For YUV we
  /// must `cvtColor` first because the packed layout isn't resizable, but we
  /// then resize before rotating so the rotate runs on the small BGR buffer.
  /// Output is byte-identical to the rotate→resize→cvtColor order because
  /// `cv.rotate` 90/180/270 is a lossless permutation, `cv.resize`
  /// (`INTER_LINEAR`) interpolates each channel independently, and the
  /// BGRA→BGR conversion is a per-pixel alpha drop.
  static cv.Mat _matFromCameraFrameMessage(Map message, Uint8List bytes) {
    return cameraFrameToBgrMat(
      cameraFrameFromRpcMessage(message, bytes),
      maxDim: message['maxDim'] as int?,
    );
  }

  ({Uint8List data, int width, int height, int matType}) _extractMatFields(
    cv.Mat image,
  ) {
    // Mat.data ignores row stride, so a non-continuous Mat (e.g. an ROI view
    // from region()) would ship scrambled pixels - pack it into a continuous
    // copy first.
    if (!image.isContinuous) {
      final cv.Mat packed = image.clone();
      try {
        final Uint8List view = packed.data;
        final Uint8List copy = Uint8List(view.length)..setAll(0, view);
        return (
          data: copy,
          width: packed.cols,
          height: packed.rows,
          matType: packed.type.value,
        );
      } finally {
        packed.dispose();
      }
    }
    return (
      data: image.data,
      width: image.cols,
      height: image.rows,
      matType: image.type.value,
    );
  }

  Future<DetectionWithSegmentationResult> _detectAndSegmentImpl({
    required String detectOp,
    required Map<String, dynamic> detectFields,
    required String segmentOp,
    required Map<String, dynamic> segmentFields,
  }) async {
    await _ensureMode(
      FaceDetectionMode.values.byName(detectFields['mode'] as String),
    );
    final detectionStopwatch = Stopwatch()..start();
    final segmentationStopwatch = Stopwatch()..start();
    final results = await Future.wait([
      _sendDetectionRequest<List<dynamic>>(detectOp, detectFields).then((r) {
        detectionStopwatch.stop();
        return _applyGates(_deserializeFacesFast(r));
      }),
      _sendSegmentationRequest<Map<String, dynamic>>(
        segmentOp,
        segmentFields,
      ).then((r) {
        segmentationStopwatch.stop();
        return _deserializeMask(r);
      }),
    ]);
    return DetectionWithSegmentationResult(
      faces: results[0] as List<Face>,
      segmentationMask: results[1] as SegmentationMask,
      detectionTimeMs: detectionStopwatch.elapsedMilliseconds,
      segmentationTimeMs: segmentationStopwatch.elapsedMilliseconds,
    );
  }

  /// Detection isolate entry point - handles face detection and embeddings.
  @pragma('vm:entry-point')
  static void _detectionIsolateEntry(_DetectionIsolateStartupData data) async {
    final SendPort mainSendPort = data.sendPort;
    final ReceivePort workerReceivePort = ReceivePort();

    _FaceDetectorCore? core;

    try {
      final faceDetectionBytes = data.faceDetectionBytes
          .materialize()
          .asUint8List();

      final model = FaceDetectionModel.values.firstWhere(
        (m) => m.name == data.modelName,
      );
      final performanceMode = PerformanceMode.values.firstWhere(
        (m) => m.name == data.performanceModeName,
      );

      final Set<Accelerator> accelerators = data.acceleratorIndices
          .map((i) => Accelerator.values[i])
          .toSet();
      final Precision precision = Precision.values[data.precisionIndex];

      core = _FaceDetectorCore();
      await core.initializeFromBuffers(
        faceDetectionBytes: faceDetectionBytes,
        model: model,
        performanceConfig: PerformanceConfig(
          mode: performanceMode,
          numThreads: data.numThreads,
        ),
        meshPoolSize: data.meshPoolSize,
        useCompiledModel: data.useCompiledModel,
        accelerators: accelerators,
        precision: precision,
        minScore: data.minScore,
        minFaceSize: data.minFaceSize,
        minFacePresenceConfidence: data.minFacePresenceConfidence,
      );

      mainSendPort.send(workerReceivePort.sendPort);
    } catch (e, st) {
      mainSendPort.send({
        'error': 'Detection isolate initialization failed: $e\n$st',
      });
      return;
    }

    // One-entry source-decode cache (issue #3): reuse the decoded source Mat
    // across a detect+embedding pair on the same encoded bytes — e.g. a
    // single-face photo whose embedding is requested right after detection —
    // avoiding a second full decode of the same image (~16 ms at 12 MP). The
    // Mat-bytes paths (detectMat/embeddingMat) don't decode and never touch
    // this cache, so intervening warped-frame detections can't evict it.
    cv.Mat? cachedSrcMat;
    Uint8List? cachedSrcBytes;

    bool bytesEqual(Uint8List a, Uint8List b) {
      if (identical(a, b)) return true;
      if (a.length != b.length) return false;
      for (int i = 0; i < a.length; i++) {
        if (a[i] != b[i]) return false;
      }
      return true;
    }

    // Returns the decoded source Mat for [bytes], reusing the cached one when
    // the encoded bytes match. The returned Mat is owned by the cache, so
    // callers must pass disposeMat: false. Throws on decode failure, matching
    // the prior inline imdecode behavior.
    cv.Mat decodeSourceCached(Uint8List bytes) {
      final cached = cachedSrcMat;
      final cachedBytes = cachedSrcBytes;
      if (cached != null &&
          cachedBytes != null &&
          !cached.isEmpty &&
          bytesEqual(bytes, cachedBytes)) {
        return cached;
      }
      final mat = cv.imdecode(bytes, cv.IMREAD_COLOR);
      if (mat.isEmpty) {
        mat.dispose();
        throwDecodeFailure();
      }
      cachedSrcMat?.dispose();
      cachedSrcMat = mat;
      cachedSrcBytes = bytes;
      return mat;
    }

    FaceDetectionMode parseMode(Map message) => FaceDetectionMode.values
        .firstWhere((m) => m.name == message['mode'] as String);

    Future<Object?> runDetect(
      _FaceDetectorCore c,
      cv.Mat mat,
      FaceDetectionMode mode, {
      bool disposeMat = true,
    }) async {
      try {
        final faces = await c.detectFacesDirect(mat, mode: mode);
        return faces.map(_faceToFastMap).toList();
      } finally {
        if (disposeMat) mat.dispose();
      }
    }

    // Embeds the face whose eight landmark doubles start at [offset] in
    // [lm] (see FaceDetector._embeddingLandmarksPayload).
    Future<Float32List> embedAt(
      _FaceDetectorCore c,
      cv.Mat mat,
      Float64List lm,
      int offset,
    ) {
      Point? optionalPoint(int i) =>
          lm[i].isNaN || lm[i + 1].isNaN ? null : Point(lm[i], lm[i + 1]);
      return c.getFaceEmbeddingFromLandmarksDirect(
        Point(lm[offset], lm[offset + 1]),
        Point(lm[offset + 2], lm[offset + 3]),
        optionalPoint(offset + 4),
        optionalPoint(offset + 6),
        mat,
      );
    }

    Future<Object?> runEmbed(
      _FaceDetectorCore c,
      cv.Mat mat,
      Float64List landmarks, {
      bool disposeMat = true,
    }) async {
      try {
        // Float32List crosses the SendPort as typed data (no boxing).
        return await embedAt(c, mat, landmarks, 0);
      } finally {
        if (disposeMat) mat.dispose();
      }
    }

    Uint8List? modelBytes(Map message, String file) {
      final Object? data = message[file];
      return data is TransferableTypedData
          ? data.materialize().asUint8List()
          : null;
    }

    serveIsolateRpc(
      mainSendPort: mainSendPort,
      receivePort: workerReceivePort,
      handlers: {
        'loadModels': (message) async {
          final c = core;
          if (c == null) {
            throw IsolateRpcExactError(
              'FaceDetectorCore not initialized in isolate',
            );
          }
          await c.loadModels(
            faceLandmarkBytes: modelBytes(message, kFaceLandmarkModel),
            irisLandmarkBytes: modelBytes(message, kIrisLandmarkModel),
            faceBlendshapesBytes: modelBytes(message, kFaceBlendshapesModel),
            embeddingBytes: modelBytes(message, kEmbeddingModel),
          );
          return null;
        },
        'detect': (message) {
          final c = core;
          if (c == null) {
            throw IsolateRpcExactError(
              'FaceDetectorCore not initialized in isolate',
            );
          }
          final mode = parseMode(message);
          // Cache the decoded source so a following 'embedding' on the same
          // bytes can reuse it instead of decoding again.
          final mat = decodeSourceCached(_extractBytes(message));
          return runDetect(c, mat, mode, disposeMat: false);
        },
        'detectMat': (message) {
          final c = core;
          if (c == null) {
            throw IsolateRpcExactError(
              'FaceDetectorCore not initialized in isolate',
            );
          }
          final mode = parseMode(message);
          return runDetect(
            c,
            _matFromMessage(message, _extractBytes(message)),
            mode,
          );
        },
        'detectCameraFrame': (message) {
          final c = core;
          if (c == null) {
            throw IsolateRpcExactError(
              'FaceDetectorCore not initialized in isolate',
            );
          }
          final mode = parseMode(message);
          return runDetect(
            c,
            _matFromCameraFrameMessage(message, _extractBytes(message)),
            mode,
          );
        },
        'embedding': (message) {
          final c = core;
          if (c == null || !c.isEmbeddingReady) {
            throw IsolateRpcExactError('Embedding not initialized in isolate');
          }
          // Reuse the source Mat decoded by the preceding 'detect' on the same
          // bytes; falls back to a fresh decode (and caches it) on a miss.
          final mat = decodeSourceCached(_extractBytes(message));
          return runEmbed(
            c,
            mat,
            message['landmarks'] as Float64List,
            disposeMat: false,
          );
        },
        'embeddingMat': (message) {
          final c = core;
          if (c == null || !c.isEmbeddingReady) {
            throw IsolateRpcExactError('Embedding not initialized in isolate');
          }
          return runEmbed(
            c,
            _matFromMessage(message, _extractBytes(message)),
            message['landmarks'] as Float64List,
          );
        },
        'embeddings': (message) async {
          final c = core;
          if (c == null || !c.isEmbeddingReady) {
            throw IsolateRpcExactError('Embedding not initialized in isolate');
          }
          // Eight doubles per face; a NaN-marked block is a face whose eye
          // landmarks were unavailable on the main isolate and maps to a
          // null entry, matching the per-face failure behavior.
          final Float64List landmarks = message['landmarks'] as Float64List;
          final cv.Mat image = cv.imdecode(
            _extractBytes(message),
            cv.IMREAD_COLOR,
          );
          try {
            final embeddings = <Float32List?>[];
            for (int i = 0; i + 7 < landmarks.length; i += 8) {
              if (landmarks[i].isNaN) {
                embeddings.add(null);
                continue;
              }
              try {
                embeddings.add(await embedAt(c, image, landmarks, i));
              } catch (_) {
                embeddings.add(null);
              }
            }
            return embeddings;
          } finally {
            image.dispose();
          }
        },
      },
      onDispose: () async {
        cachedSrcMat?.dispose();
        cachedSrcMat = null;
        cachedSrcBytes = null;
        core?.dispose();
        core = null;
      },
    );
  }

  /// Segmentation isolate entry point - handles selfie segmentation.
  @pragma('vm:entry-point')
  static void _segmentationIsolateEntry(
    _SegmentationIsolateStartupData data,
  ) async {
    final SendPort mainSendPort = data.sendPort;
    final ReceivePort workerReceivePort = ReceivePort();

    SelfieSegmentation? segmenter;

    try {
      final modelBytes = data.modelBytes.materialize().asUint8List();

      final performanceMode = PerformanceMode.values.firstWhere(
        (m) => m.name == data.performanceModeName,
      );

      final SegmentationModel model = SegmentationModel.values[data.modelIndex];

      final config = SegmentationConfig(
        model: model,
        performanceConfig: PerformanceConfig(
          mode: performanceMode,
          numThreads: data.numThreads,
        ),
        maxOutputSize: data.maxOutputSize,
        validateModel: data.validateModel,
        useIsolate: false,
      );

      if (data.useCompiledModel) {
        final Set<Accelerator> accelerators = data.acceleratorIndices
            .map((i) => Accelerator.values[i])
            .toSet();
        final Precision precision = Precision.values[data.precisionIndex];
        try {
          segmenter = await SelfieSegmentation.createCompiledFromBuffer(
            modelBytes,
            config: config,
            accelerators: accelerators,
            precision: precision,
          );
        } catch (e) {
          debugPrint(
            'face_detection_tflite: CompiledModel segmentation unavailable '
            'for ${data.modelName}; falling back to Interpreter: $e',
          );
        }
      }
      segmenter ??= await SelfieSegmentation.createFromBuffer(
        modelBytes,
        config: config,
      );

      mainSendPort.send(workerReceivePort.sendPort);
    } catch (e, st) {
      mainSendPort.send({
        'error': 'Segmentation isolate initialization failed: $e\n$st',
      });
      return;
    }

    Future<Object?> runSegment(
      Future<SegmentationMask> Function() produce,
      int outputFormatIndex,
      double binaryThreshold, {
      cv.Mat? mat,
    }) async {
      try {
        final mask = await produce();
        return _serializeMask(
          mask,
          IsolateOutputFormat.values[outputFormatIndex],
          binaryThreshold,
        );
      } on SegmentationException catch (e) {
        // Preserve the exact wire format (no "Bad state:"/stack wrapping).
        throw IsolateRpcExactError(
          'SegmentationException(${e.code}): ${e.message}',
        );
      } finally {
        mat?.dispose();
      }
    }

    serveIsolateRpc(
      mainSendPort: mainSendPort,
      receivePort: workerReceivePort,
      handlers: {
        'segment': (message) {
          final s = segmenter;
          if (s == null) {
            throw IsolateRpcExactError(
              'Segmentation not initialized in isolate',
            );
          }
          final bytes = _extractBytes(message);
          return runSegment(
            () => s.callFromBytes(bytes),
            message['outputFormat'] as int,
            message['binaryThreshold'] as double,
          );
        },
        'segmentMat': (message) {
          final s = segmenter;
          if (s == null) {
            throw IsolateRpcExactError(
              'Segmentation not initialized in isolate',
            );
          }
          final outputFormat = message['outputFormat'] as int;
          final binaryThreshold = message['binaryThreshold'] as double;
          final mat = _matFromMessage(message, _extractBytes(message));
          return runSegment(
            () => s.call(mat),
            outputFormat,
            binaryThreshold,
            mat: mat,
          );
        },
        'segmentCameraFrame': (message) {
          final s = segmenter;
          if (s == null) {
            throw IsolateRpcExactError(
              'Segmentation not initialized in isolate',
            );
          }
          final outputFormat = message['outputFormat'] as int;
          final binaryThreshold = message['binaryThreshold'] as double;
          final frameMat = _matFromCameraFrameMessage(
            message,
            _extractBytes(message),
          );
          return runSegment(
            () => s.call(frameMat),
            outputFormat,
            binaryThreshold,
            mat: frameMat,
          );
        },
      },
      onDispose: () async {
        segmenter?.dispose();
        segmenter = null;
      },
    );
  }

  /// Serializes a segmentation mask for isolate transfer.
  static Map<String, dynamic> _serializeMask(
    SegmentationMask mask,
    IsolateOutputFormat format,
    double binaryThreshold,
  ) {
    final result = <String, dynamic>{
      'width': mask.width,
      'height': mask.height,
      'originalWidth': mask.originalWidth,
      'originalHeight': mask.originalHeight,
      'padding': mask.padding,
    };

    switch (format) {
      case IsolateOutputFormat.float32:
        result['data'] = TransferableTypedData.fromList([mask.internalData]);
        result['dataFormat'] = 'float32';
      case IsolateOutputFormat.uint8:
        result['data'] = TransferableTypedData.fromList([mask.toUint8()]);
        result['dataFormat'] = 'uint8';
      case IsolateOutputFormat.binary:
        result['data'] = TransferableTypedData.fromList([
          mask.toBinary(threshold: binaryThreshold),
        ]);
        result['dataFormat'] = 'binary';
        result['binaryThreshold'] = binaryThreshold;
    }

    if (mask is MulticlassSegmentationMask) {
      result['classData'] = TransferableTypedData.fromList([
        mask.internalClassData,
      ]);
    }

    return result;
  }

  /// Deserializes a segmentation mask from isolate transfer data.
  static SegmentationMask _deserializeMask(Map<String, dynamic> map) {
    final width = map['width'] as int;
    final height = map['height'] as int;
    final originalWidth = map['originalWidth'] as int;
    final originalHeight = map['originalHeight'] as int;
    final padding = List<double>.unmodifiable(
      (map['padding'] as List).cast<double>(),
    );

    final dataFormat = map['dataFormat'] as String? ?? 'float32';
    final rawData = map['data'] as TransferableTypedData;

    Float32List data;
    switch (dataFormat) {
      case 'float32':
        data = rawData.materialize().asFloat32List();
      case 'uint8':
        final uint8 = rawData.materialize().asUint8List();
        data = Float32List(uint8.length);
        for (int i = 0; i < uint8.length; i++) {
          data[i] = uint8[i] / 255.0;
        }
      case 'binary':
        final binary = rawData.materialize().asUint8List();
        data = Float32List(binary.length);
        for (int i = 0; i < binary.length; i++) {
          data[i] = binary[i] == 255 ? 1.0 : 0.0;
        }
      default:
        throw ArgumentError('Unknown data format: $dataFormat');
    }

    final classDataTd = map['classData'] as TransferableTypedData?;
    if (classDataTd != null) {
      final classData = classDataTd.materialize().asFloat32List();
      return MulticlassSegmentationMask.internal(
        internalData: data,
        width: width,
        height: height,
        originalWidth: originalWidth,
        originalHeight: originalHeight,
        padding: padding,
        internalClassData: classData,
      );
    }

    return SegmentationMask.internal(
      internalData: data,
      width: width,
      height: height,
      originalWidth: originalWidth,
      originalHeight: originalHeight,
      padding: padding,
    );
  }
}

class _FaceDetectorWorker extends IsolateWorkerBase {
  @override
  String get workerDisposeOp => 'dispose';

  Future<void> initialize({
    required Uint8List faceDetectionBytes,
    required FaceDetectionModel model,
    required PerformanceConfig performanceConfig,
    required int meshPoolSize,
    required bool useCompiledModel,
    Set<Accelerator> accelerators = const {Accelerator.gpu, Accelerator.cpu},
    Precision precision = Precision.fp32,
    double minScore = 0.0,
    double minFaceSize = 0.0,
    double minFacePresenceConfidence = kDefaultMinFacePresenceConfidence,
  }) async {
    await initWorker(
      (sendPort) => Isolate.spawn(
        FaceDetector._detectionIsolateEntry,
        _DetectionIsolateStartupData(
          sendPort: sendPort,
          faceDetectionBytes: TransferableTypedData.fromList([
            faceDetectionBytes,
          ]),
          modelName: model.name,
          performanceModeName: performanceConfig.mode.name,
          numThreads: performanceConfig.numThreads,
          meshPoolSize: meshPoolSize,
          useCompiledModel: useCompiledModel,
          acceleratorIndices: accelerators.map((a) => a.index).toList(),
          precisionIndex: precision.index,
          minScore: minScore,
          minFaceSize: minFaceSize,
          minFacePresenceConfidence: minFacePresenceConfidence,
        ),
        debugName: 'FaceDetector.detection',
      ),
      timeout: const Duration(seconds: 30),
      timeoutMessage: 'Detection isolate initialization timed out',
    );
  }
}

/// Iris point slice indices within the concatenated iris landmark output.
/// Left eye:  indices [_kLeftIrisStart, _kLeftIrisEnd)  → 5 iris keypoints at positions 71-75
/// Right eye: indices [_kRightIrisStart, _kRightIrisEnd) → 5 iris keypoints at positions 147-151
const int _kLeftIrisStart = 71;
const int _kLeftIrisEnd = 76;
const int _kRightIrisStart = 147;
const int _kRightIrisEnd = 152;

/// Test-only: exposes the shared face alignment computation for unit tests.
@visibleForTesting
({double theta, double cx, double cy, double size}) testComputeFaceAlignment(
  Detection det,
  double imgW,
  double imgH,
) => geom.computeFaceAlignment(det, imgW, imgH);

/// Test-only: exposes the shared mesh-to-absolute transform for unit tests.
@visibleForTesting
List<Point> testTransformMeshToAbsolute(
  List<List<double>> lmNorm,
  double cx,
  double cy,
  double size,
  double theta,
) => geom.transformMeshToAbsolute(lmNorm, cx, cy, size, theta);

/// Test-only: returns a fresh inference-lock `run` function for unit tests.
@visibleForTesting
Future<T> Function<T>(Future<T> Function() fn) testCreateInferenceLockRunner() {
  final lock = AsyncLock();
  return lock.run;
}

/// Test-only: exposes the internal iris-center computation for unit tests.
@visibleForTesting
Point testFindIrisCenterFromPoints(List<Point> irisPoints) =>
    irisCenterFromPoints(irisPoints);

/// Test-only: exposes the private mask-serialization logic for unit tests.
@visibleForTesting
Map<String, dynamic> testSerializeMask(
  SegmentationMask mask,
  IsolateOutputFormat format,
  double binaryThreshold,
) => FaceDetector._serializeMask(mask, format, binaryThreshold);

/// Test-only: exposes the private mask-deserialization logic for unit tests.
@visibleForTesting
SegmentationMask testDeserializeMask(Map<String, dynamic> map) =>
    FaceDetector._deserializeMask(map);
