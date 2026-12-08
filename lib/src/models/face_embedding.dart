part of '../native/face_native_lib.dart';

/// Model name for the MobileFaceNet embedding model.
const kEmbeddingModel = 'mobilefacenet.tflite';

/// Generates face embeddings (identity vectors) from aligned face crops.
///
/// Uses the MobileFaceNet model to produce 192-dimensional embedding vectors
/// that represent a face's identity. These embeddings can be compared using
/// cosine similarity to determine if two faces belong to the same person.
///
/// The model expects 112×112 RGB face images as input. For best results,
/// faces should be aligned (eyes horizontal, centered, face fills the frame).
///
/// ## Usage
///
/// ```dart
/// final embedding = await FaceEmbedding.create();
///
/// // Get embedding from an aligned face crop
/// final vector = await embedding(alignedFaceCrop);
/// print('Embedding dimension: ${vector.length}'); // 192
///
/// // Compare two embeddings
/// final similarity = FaceEmbedding.cosineSimilarity(vector1, vector2);
/// if (similarity > 0.6) {
///   print('Same person!');
/// }
///
/// // Clean up
/// embedding.dispose();
/// ```
///
/// ## Integration with FaceDetector
///
/// For the full face recognition pipeline, use [FaceDetector.getFaceEmbedding]
/// which handles face detection, alignment, and embedding extraction:
///
/// ```dart
/// final detector = FaceDetector();
/// await detector.initialize();
///
/// final faces = await detector.detectFacesFromBytes(imageBytes);
/// final embedding = await detector.getFaceEmbedding(faces.first, imageBytes);
/// ```
class FaceEmbedding with _TfliteModelDisposable {
  @override
  final Interpreter? _itp;
  final CompiledModel? _compiledModel;
  final int _inW, _inH;
  late final TensorFloat32Views _views;
  late final List<int> _outputShape;
  late final List<List<List<List<double>>>> _input4dCache;
  late final int _embeddingDim;

  /// Default tensor-conversion scratch, reused across calls (same pattern as
  /// [IrisLandmark]). Callers running calls concurrently on one instance must
  /// pass their own [call] buffer.
  late final Float32List _scratchBuf = Float32List(_inW * _inH * 3);

  FaceEmbedding._(this._itp, this._inW, this._inH) : _compiledModel = null;

  FaceEmbedding._compiled(CompiledModel compiledModel, this._inW, this._inH)
    : _itp = null,
      _compiledModel = compiledModel;

  /// Creates and initializes a face embedding model instance.
  ///
  /// This factory method loads the MobileFaceNet TensorFlow Lite model
  /// from package assets and prepares it for inference.
  ///
  /// The [performanceConfig] parameter enables hardware acceleration delegates.
  /// Use [PerformanceConfig.xnnpack()] for 2-5x speedup on CPU.
  ///
  /// Returns a fully initialized [FaceEmbedding] instance ready to generate
  /// face embeddings.
  ///
  /// Example:
  /// ```dart
  /// // Default (XNNPACK enabled)
  /// final embedding = await FaceEmbedding.create();
  ///
  /// // With custom configuration
  /// final embedding = await FaceEmbedding.create(
  ///   performanceConfig: PerformanceConfig.xnnpack(numThreads: 4),
  /// );
  /// ```
  ///
  /// [loadModelBytes] loads a model file by its bare name, such as
  /// `mobilefacenet.tflite`. Null uses a shared [FaceModelDownloader]
  /// that downloads from the models-v1 release on first use and caches
  /// the files; pass `FaceModelAssetLoader().call` to load models the app
  /// bundled with `dart run face_detection_tflite:download_models`.
  ///
  /// Throws [StateError] if the model cannot be loaded or initialized.
  static Future<FaceEmbedding> create({
    InterpreterOptions? options,
    PerformanceConfig? performanceConfig,
    Future<Uint8List> Function(String modelFileName)? loadModelBytes,
  }) => _createWithLoader(
    load: (opts) async => Interpreter.fromBuffer(
      await resolveModelBytesLoader(loadModelBytes)(kEmbeddingModel),
      options: opts,
    ),
    options: options,
    performanceConfig: performanceConfig,
  );

  /// Creates a face embedding model from pre-loaded model bytes.
  ///
  /// This is primarily used by [FaceDetector] to initialize models
  /// in a background isolate where asset loading is not available.
  ///
  /// The [modelBytes] parameter should contain the raw TFLite model file contents.
  static Future<FaceEmbedding> createFromBuffer(
    Uint8List modelBytes, {
    PerformanceConfig? performanceConfig,
  }) => _createWithLoader(
    load: (opts) => Interpreter.fromBuffer(modelBytes, options: opts),
    performanceConfig: performanceConfig,
    useIsolateInterpreter: false,
  );

  /// Creates a face embedding model backed by LiteRT CompiledModel.
  static Future<FaceEmbedding> createCompiledFromBuffer(
    Uint8List modelBytes, {
    Set<Accelerator> accelerators = const {Accelerator.gpu, Accelerator.cpu},
    Precision precision = Precision.fp32,
  }) async {
    // MobileFaceNet fails strict-GPU compilation (unsupported ops) but runs
    // ~3.7x faster than CPU with GPU|CPU partitioning, so use the fallback
    // helper rather than pinning to either accelerator.
    final CompiledModel compiledModel = compiledModelFromBufferAuto(
      modelBytes,
      accelerators: accelerators,
      precision: precision,
      onGpuFallback: _onGpuFallback,
    );
    final int side;
    try {
      side = compiledSquareInputSide(
        compiledModel,
        label: 'Compiled face embedding',
      );
    } catch (_) {
      compiledModel.close();
      rethrow;
    }
    final obj = FaceEmbedding._compiled(compiledModel, side, side);
    try {
      obj._initializeCompiledModel();
      return obj;
    } catch (_) {
      obj.dispose();
      rethrow;
    }
  }

  void _initializeCompiledModel() {
    final CompiledModel compiledModel = _compiledModel!;
    if (compiledModel.outputCount != 1) {
      throw UnsupportedError(
        'Compiled face embedding expects one output tensor; got '
        '${compiledModel.outputCount}.',
      );
    }
    _embeddingDim = compiledFloatCount(
      compiledModel.outputByteSizes.single,
      label: 'Compiled face embedding output[0]',
    );
  }

  static Future<FaceEmbedding> _createWithLoader({
    required FutureOr<Interpreter> Function(InterpreterOptions) load,
    InterpreterOptions? options,
    PerformanceConfig? performanceConfig,
    bool useIsolateInterpreter = true,
  }) => _buildModel(
    load: load,
    options: options,
    performanceConfig: performanceConfig,
    useIsolateInterpreter: useIsolateInterpreter,
    construct: FaceEmbedding._,
    initTensors: (obj, iso) =>
        obj._initializeTensors(useIsolateInterpreter: iso),
  );

  /// Shared tensor initialization logic.
  ///
  /// When [useIsolateInterpreter] is false, inference runs directly via
  /// `_itp.invoke()` instead of spawning a nested isolate. This should be
  /// used when the model is already running inside a background isolate
  /// (e.g. via [FaceDetector]) to avoid nested isolate issues.
  Future<void> _initializeTensors({bool useIsolateInterpreter = true}) async {
    final Interpreter itp = _itp!;
    _outputShape = List<int>.unmodifiable(itp.getOutputTensor(0).shape);
    _embeddingDim = _outputShape.last;
    _views = TensorFloat32Views.capture(itp);
    _input4dCache = createNHWCTensor4D(_inH, _inW);
    if (useIsolateInterpreter) {
      _iso = await InterpreterFactory.createIsolateIfNeeded(itp, _delegate);
    }
  }

  /// The expected input width for the embedding model (112 pixels).
  int get inputWidth => _inW;

  /// The expected input height for the embedding model (112 pixels).
  int get inputHeight => _inH;

  /// The dimension of the output embedding vector.
  int get embeddingDimension => _embeddingDim;

  /// Generates a face embedding from an aligned face crop using cv.Mat.
  ///
  /// Accepts a cv.Mat directly, providing better performance by avoiding
  /// image format conversions.
  ///
  /// The [faceCrop] parameter should contain an aligned face as cv.Mat.
  /// The Mat is NOT disposed by this method - caller is responsible for disposal.
  ///
  /// The optional [buffer] parameter allows reusing a pre-allocated Float32List
  /// for the tensor conversion to reduce GC pressure.
  ///
  /// Returns a [Float32List] containing the L2-normalized embedding vector.
  ///
  /// Example:
  /// ```dart
  /// final faceCropMat = cv.imdecode(bytes, cv.IMREAD_COLOR);
  /// final embedding = await faceEmbedding.call(faceCropMat);
  /// faceCropMat.dispose();
  /// ```
  Future<Float32List> call(cv.Mat faceCrop, {Float32List? buffer}) async {
    final ImageTensor pack = convertImageToTensor(
      faceCrop,
      outW: _inW,
      outH: _inH,
      buffer: buffer ?? _scratchBuf,
    );

    final CompiledModel? compiledModel = _compiledModel;
    if (compiledModel != null) {
      // Copying runAsync is the official LiteRT pattern for host-side data
      // (the C++ Write/Read API is lock+memcpy+unlock); the Metal accelerator
      // only supports MetalBufferPacked tensor buffers, so host zero-copy is
      // not available on the GPU path.
      final List<Float32List> outputs = await compiledModel.runAsync([
        pack.tensorNHWC,
      ]);
      return _normalizeEmbeddingImpl(outputs[0]);
    }

    if (_iso == null) {
      _views.inputs[0].setAll(0, pack.tensorNHWC);
      _itp!.invoke();
      return _normalizeEmbeddingImpl(Float32List.fromList(_views.outputs[0]));
    } else {
      fillNHWC4D(pack.tensorNHWC, _input4dCache, _inH, _inW);
      final List<List<List<List<List<double>>>>> inputs = [_input4dCache];

      final Map<int, Object> outputs = <int, Object>{
        0: allocTensorShape(_outputShape),
      };

      await _iso!.runForMultipleInputs(inputs, outputs);

      final Float32List embedding = flattenDynamicTensor(outputs[0]);
      return _normalizeEmbeddingImpl(embedding);
    }
  }

  /// Computes the cosine similarity between two embedding vectors.
  ///
  /// Cosine similarity measures the angle between two vectors, ranging from
  /// -1 (opposite) to 1 (identical). For face embeddings:
  /// - Values > 0.6 strongly suggest the same person
  /// - Values > 0.5 suggest the same person
  /// - Values < 0.3 suggest different people
  ///
  /// Both [a] and [b] should be L2-normalized embeddings (as returned by [call]).
  /// If not normalized, this method will still work but may give different thresholds.
  ///
  /// Example:
  /// ```dart
  /// final similarity = FaceEmbedding.cosineSimilarity(embedding1, embedding2);
  /// if (similarity > 0.6) {
  ///   print('Very likely the same person');
  /// }
  /// ```
  static double cosineSimilarity(Float32List a, Float32List b) {
    if (a.length != b.length) {
      throw ArgumentError(
        'Embedding dimensions must match: ${a.length} vs ${b.length}',
      );
    }

    double dot = 0.0;
    double normA = 0.0;
    double normB = 0.0;

    for (int i = 0; i < a.length; i++) {
      dot += a[i] * b[i];
      normA += a[i] * a[i];
      normB += b[i] * b[i];
    }

    final double denom = math.sqrt(normA) * math.sqrt(normB);
    return denom > 0 ? dot / denom : 0.0;
  }

  /// Computes the Euclidean (L2) distance between two embedding vectors.
  ///
  /// Euclidean distance measures the straight-line distance between two points.
  /// For face embeddings:
  /// - Values < 0.6 strongly suggest the same person
  /// - Values < 0.8 suggest the same person
  /// - Values > 1.0 suggest different people
  ///
  /// Note: Threshold values assume normalized embeddings.
  ///
  /// Example:
  /// ```dart
  /// final distance = FaceEmbedding.euclideanDistance(embedding1, embedding2);
  /// if (distance < 0.6) {
  ///   print('Very likely the same person');
  /// }
  /// ```
  static double euclideanDistance(Float32List a, Float32List b) {
    if (a.length != b.length) {
      throw ArgumentError(
        'Embedding dimensions must match: ${a.length} vs ${b.length}',
      );
    }

    double sum = 0.0;
    for (int i = 0; i < a.length; i++) {
      final double diff = a[i] - b[i];
      sum += diff * diff;
    }
    return math.sqrt(sum);
  }

  /// Releases all TensorFlow Lite resources held by this model.
  ///
  /// Call this when you're done using the face embedding model to free up memory.
  /// After calling dispose, this instance cannot be used for inference.
  ///
  /// **Note:** Most users should call [FaceDetector.dispose] instead, which
  /// automatically disposes all internal models (detection, mesh, iris, and embedding).
  void dispose() {
    if (_disposed) return;
    _compiledModel?.close();
    _doDispose();
  }
}

/// Computes alignment parameters for extracting a face crop suitable for embedding.
///
/// This function calculates the optimal crop region for face recognition based on
/// eye positions. The alignment ensures:
/// - Eyes are horizontally aligned
/// - Face is centered in the crop
/// - Adequate padding around the face
///
/// The [leftEye] and [rightEye] parameters are the eye center positions in
/// absolute pixel coordinates.
///
/// Returns [AlignedRoi] with center, size, and rotation parameters.
AlignedRoi computeEmbeddingAlignment({
  required Point leftEye,
  required Point rightEye,
}) {
  final double dx = rightEye.x - leftEye.x;
  final double dy = rightEye.y - leftEye.y;
  final double theta = math.atan2(dy, dx);

  final double eyeDist = math.sqrt(dx * dx + dy * dy);

  final double size = eyeDist * 2.5;

  final double eyeCx = (leftEye.x + rightEye.x) * 0.5;
  final double eyeCy = (leftEye.y + rightEye.y) * 0.5;

  final double ct = math.cos(theta);
  final double st = math.sin(theta);
  final double offsetY = size * 0.15;
  final double cx = eyeCx - offsetY * st;
  final double cy = eyeCy + offsetY * ct;

  return AlignedRoi(cx, cy, size, theta);
}

Float32List _normalizeEmbeddingImpl(Float32List embedding) {
  double norm = 0.0;
  for (int i = 0; i < embedding.length; i++) {
    norm += embedding[i] * embedding[i];
  }
  norm = math.sqrt(norm);
  if (norm > 0) {
    final Float32List normalized = Float32List(embedding.length);
    for (int i = 0; i < embedding.length; i++) {
      normalized[i] = embedding[i] / norm;
    }
    return normalized;
  }
  return embedding;
}

/// Test-only: exposes the private embedding-normalization logic for unit tests.
@visibleForTesting
Float32List testNormalizeEmbedding(Float32List embedding) =>
    _normalizeEmbeddingImpl(embedding);
