part of '../native/face_native_lib.dart';

/// Generates face embeddings (identity vectors) from aligned face crops.
///
/// Uses Intel's face-reidentification-retail-0095 model (converted to
/// TensorFlow Lite) to produce 256-dimensional, L2-normalized embedding
/// vectors that represent a face's identity. Compare two embeddings with
/// [cosineSimilarity] to decide whether they belong to the same person.
///
/// The model expects a 128x128 RGB face crop aligned to its template. Use
/// [computeEmbeddingTransform] to build that crop from face landmarks, or
/// let [FaceDetector.getFaceEmbedding] do detection, alignment and inference
/// for you.
///
/// Embeddings from 6.x (MobileFaceNet, 192 values) are not comparable with
/// these: re-embed stored faces after upgrading.
///
/// ## Usage
///
/// ```dart
/// final embedding = await FaceEmbedding.create();
///
/// // Get embedding from an aligned 128x128 face crop
/// final vector = await embedding(alignedFaceCrop);
/// print('Embedding dimension: ${vector.length}'); // 256
///
/// // Compare two embeddings
/// final similarity = FaceEmbedding.cosineSimilarity(vector1, vector2);
/// if (similarity > 0.34) {
///   print('Same person');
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
  /// This factory method loads the face embedding TensorFlow Lite model
  /// ([kEmbeddingModel]) and prepares it for inference.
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
  /// [models] says where the model file comes from. Null uses
  /// [FaceModels.bundled]: the files the app bundled with
  /// `dart run face_detection_tflite:download_models`. Only the files this
  /// configuration needs ([FaceDetector.modelFilesFor]) are loaded. A file
  /// that cannot be loaded throws a [FaceModelException].
  ///
  /// Throws [StateError] if the model cannot be initialized.
  static Future<FaceEmbedding> create({
    InterpreterOptions? options,
    PerformanceConfig? performanceConfig,
    FaceModels? models,
  }) => _createWithLoader(
    load: (opts) async {
      registerFaceModelNotice();
      return Interpreter.fromBuffer(
        await (models ?? FaceModels.bundled()).load(kEmbeddingModel),
        options: opts,
      );
    },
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
    // Use the GPU-with-CPU-fallback helper rather than pinning to either
    // accelerator: if strict-GPU compilation rejects an op, the model still
    // runs with GPU|CPU partitioning.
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

  /// The expected input width for the embedding model (128 pixels).
  int get inputWidth => _inW;

  /// The expected input height for the embedding model (128 pixels).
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
  /// -1 (opposite) to 1 (identical). Thresholds for this package's
  /// embeddings (measured on LFW and AgeDB-30 photos aligned the way
  /// [FaceDetector.getFaceEmbedding] aligns them):
  /// - 0.34: about 1 false match in 1,000 different-person pairs on LFW
  ///   (FAR 1e-3). A good default for "same person".
  /// - 0.27 (LFW) and 0.22 (AgeDB-30, large age gaps): the thresholds with
  ///   the best overall accuracy, at the cost of more false matches.
  ///
  /// Raise the threshold when a false match is costly. Both [a] and [b]
  /// should be L2-normalized embeddings (as returned by [call]).
  ///
  /// Example:
  /// ```dart
  /// final similarity = FaceEmbedding.cosineSimilarity(embedding1, embedding2);
  /// if (similarity > 0.34) {
  ///   print('Same person');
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
  /// For L2-normalized embeddings it is a function of the cosine similarity
  /// `c`: `sqrt(2 - 2c)`. The cosine thresholds of [cosineSimilarity]
  /// therefore become distances: 0.34 is about 1.15, 0.27 about 1.21 and
  /// 0.22 about 1.25. Smaller distances mean more similar faces.
  ///
  /// Example:
  /// ```dart
  /// final distance = FaceEmbedding.euclideanDistance(embedding1, embedding2);
  /// if (distance < 1.15) {
  ///   print('Same person');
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

/// ArcFace 112x112 template positions of the left eye, right eye, nose tip,
/// left mouth corner and right mouth corner ("left" and "right" as seen in
/// the image).
const List<double> _kArcTemplate = <double>[
  38.2946, 51.6963, //
  73.5318, 51.5014, //
  56.0252, 71.7366, //
  41.5493, 92.3655, //
  70.7299, 92.2041, //
];

/// Computes the affine warp that aligns a face for the embedding model.
///
/// Returns the 2x3 matrix `M` (row-major: `m00, m01, m02, m10, m11, m12`)
/// that maps source-image pixels to a [outputSize] x [outputSize] crop.
/// `M = K * S`, where:
/// - `S` is the similarity transform (rotation, uniform scale and
///   translation) that best maps the face landmarks onto the ArcFace
///   112x112 template. With [noseTip] and [mouth] it is the 4-point
///   least-squares (Umeyama) fit of the eyes, the nose tip and the mouth
///   centre; with eyes only it is the exact 2-point fit.
/// - `K = [[R/96, 0, -8R/96], [0, R/112, 0]]` (R = [outputSize]) maps the
///   ArcFace template to the 96x112 template of Intel's
///   face-reidentification-retail-0095, scaled to R.
///
/// [leftEye] and [rightEye] are the eye centres in absolute pixels, as
/// `face.landmarks` reports them (the eye on the left of the image first).
/// [mouth] is the mouth centre.
///
/// Warp with INTER_LINEAR and a black border, as [FaceDetector] does.
List<double> computeEmbeddingTransform({
  required Point leftEye,
  required Point rightEye,
  Point? noseTip,
  Point? mouth,
  int outputSize = 128,
}) {
  final List<double> src = <double>[
    leftEye.x,
    leftEye.y,
    rightEye.x,
    rightEye.y,
  ];
  final List<double> dst = <double>[
    _kArcTemplate[0],
    _kArcTemplate[1],
    _kArcTemplate[2],
    _kArcTemplate[3],
  ];
  if (noseTip != null && mouth != null) {
    src.addAll(<double>[noseTip.x, noseTip.y, mouth.x, mouth.y]);
    dst.addAll(<double>[
      _kArcTemplate[4],
      _kArcTemplate[5],
      (_kArcTemplate[6] + _kArcTemplate[8]) / 2,
      (_kArcTemplate[7] + _kArcTemplate[9]) / 2,
    ]);
  }
  final List<double> s = similarityTransformFit(src, dst);
  final double r = outputSize.toDouble();
  final double kx = r / 96.0;
  final double ky = r / 112.0;
  final double kt = -8.0 * r / 96.0;
  return <double>[
    kx * s[0],
    kx * s[1],
    kx * s[2] + kt,
    ky * s[3],
    ky * s[4],
    ky * s[5],
  ];
}

/// Least-squares similarity transform (Umeyama, no reflection) mapping the
/// points [src] onto [dst], both given as interleaved `x, y` pairs.
///
/// Returns the 2x3 matrix row-major (`a, -b, tx, b, a, ty`). For two points
/// the fit is exact. Throws [ArgumentError] when the lists differ in length,
/// hold fewer than two points, or the source points all coincide.
@visibleForTesting
List<double> similarityTransformFit(List<double> src, List<double> dst) {
  if (src.length != dst.length || src.length < 4 || src.length.isOdd) {
    throw ArgumentError('similarityTransformFit needs matching point lists');
  }
  final int n = src.length ~/ 2;
  double msx = 0, msy = 0, mdx = 0, mdy = 0;
  for (int i = 0; i < n; i++) {
    msx += src[2 * i];
    msy += src[2 * i + 1];
    mdx += dst[2 * i];
    mdy += dst[2 * i + 1];
  }
  msx /= n;
  msy /= n;
  mdx /= n;
  mdy /= n;
  double sxx = 0, numA = 0, numB = 0;
  for (int i = 0; i < n; i++) {
    final double x = src[2 * i] - msx;
    final double y = src[2 * i + 1] - msy;
    final double u = dst[2 * i] - mdx;
    final double v = dst[2 * i + 1] - mdy;
    sxx += x * x + y * y;
    numA += x * u + y * v;
    numB += x * v - y * u;
  }
  if (sxx <= 0) {
    throw ArgumentError('similarityTransformFit: source points coincide');
  }
  final double a = numA / sxx;
  final double b = numB / sxx;
  return <double>[
    a,
    -b,
    mdx - (a * msx - b * msy),
    b,
    a,
    mdy - (b * msx + a * msy),
  ];
}

/// Warps [src] with the 2x3 affine [matrix] (row-major) into an
/// [outSize] x [outSize] crop, using INTER_LINEAR and a black border.
///
/// Returns the crop; the caller must dispose it. Throws a [StateError] when
/// [src] is empty, which OpenCV refuses with a C++ exception (see
/// [_decodeImageBytes]).
cv.Mat _warpAffineSquare(cv.Mat src, List<double> matrix, int outSize) {
  if (src.isEmpty) _throwUnusableSize(src.cols, src.rows);
  final cv.Mat m = cv.Mat.zeros(2, 3, cv.MatType.CV_64FC1);
  try {
    for (int i = 0; i < 6; i++) {
      m.set<double>(i ~/ 3, i % 3, matrix[i]);
    }
    return cv.warpAffine(
      src,
      m,
      (outSize, outSize),
      flags: cv.INTER_LINEAR,
      borderMode: cv.BORDER_CONSTANT,
      borderValue: cv.Scalar.black,
    );
  } finally {
    m.dispose();
  }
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
