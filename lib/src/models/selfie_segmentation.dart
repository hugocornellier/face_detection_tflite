part of '../native/face_native_lib.dart';

/// Minimum input image size (smaller images rejected).
const int kMinSegmentationInputSize = 16;

/// Model input width for all segmentation variants.
const int _segmentationInputWidth = 256;

/// Returns the model input height for a given [SegmentationModel] variant.
int _inputHeightFor(SegmentationModel model) => switch (model) {
  SegmentationModel.landscape => 144,
  _ => 256,
};

/// Returns the expected output channels for a given [SegmentationModel] variant.
int _expectedOutputChannels(SegmentationModel model) => switch (model) {
  SegmentationModel.multiclass => 6,
  _ => 1,
};

/// Native-only convenience: list of all multiclass person classes
/// (everything except background).
const List<int> kSegmentationAllPersonClasses = <int>[
  SegmentationClass.hair,
  SegmentationClass.bodySkin,
  SegmentationClass.faceSkin,
  SegmentationClass.clothes,
  SegmentationClass.other,
];

/// Performs selfie/person segmentation using MediaPipe TFLite models.
///
/// Generates a per-pixel probability mask separating foreground (person)
/// from background. Works on full images - no face detection required.
///
/// See the official model cards for architecture details, training data, and
/// intended use cases:
/// - Selfie segmentation: https://mediapipe.page.link/selfiesegmentation-mc
///   (local copy: `doc/model_cards/selfie_segmentation_model_card.pdf`)
/// - Multiclass segmentation:
///   (local copy: `doc/model_cards/multiclass_segmentation_model_card.pdf`)
///
/// ## Model Variants
///
/// Three model variants are available via [SegmentationConfig.model]:
///
/// - **[SegmentationModel.general]** (default): Binary person/background,
///   ~244KB, 256x256 input, single-channel sigmoid output.
/// - **[SegmentationModel.landscape]**: Binary person/background optimized
///   for 16:9 video, ~244KB, 144x256 input.
/// - **[SegmentationModel.multiclass]**: 6-class body part segmentation,
///   ~16MB, 256x256 input. Returns [MulticlassSegmentationMask] with
///   per-class accessors (hair, face, body, clothes, etc.).
///
/// ## Platform Support
///
/// All model variants work on all platforms. Binary models (general/landscape)
/// use the `Convolution2DTransposeBias` custom op which is bundled for each platform.
///
/// | Platform | Delegate | Notes |
/// |----------|----------|-------|
/// | iOS | Metal GPU | Custom ops statically linked via CocoaPods |
/// | Android | GPU/CPU | Custom ops built via CMake, loaded at runtime |
/// | macOS | CPU | Custom ops bundled as dylib |
/// | Linux | CPU | Custom ops bundled as .so |
/// | Windows | CPU | Custom ops bundled as dll |
///
/// ## Example
///
/// ```dart
/// // Default: fast binary segmentation (~244KB model)
/// final segmenter = await SelfieSegmentation.create();
/// final mask = await segmenter(imageBytes);
/// final binary = mask.toBinary(threshold: 0.5);
/// segmenter.dispose();
///
/// // Multiclass: per-class body part segmentation (~16MB model)
/// final multiSeg = await SelfieSegmentation.create(
///   config: SegmentationConfig(model: SegmentationModel.multiclass),
/// );
/// final multiMask = await multiSeg(imageBytes);
/// if (multiMask is MulticlassSegmentationMask) {
///   final hair = multiMask.hairMask;
/// }
/// multiSeg.dispose();
/// ```
///
/// ## Memory Considerations (varies by model)
///
/// - **General/Landscape**: ~244KB model + ~768KB buffers
/// - **Multiclass**: ~16MB model + ~2.3MB buffers
///
/// ## Integration with FaceDetector
///
/// For combined face detection and segmentation, use [FaceDetector]:
///
/// ```dart
/// final detector = FaceDetector();
/// await detector.initialize();
/// await detector.initializeSegmentation();
///
/// final faces = await detector.detectFacesFromBytes(imageBytes);
/// final mask = await detector.getSegmentationMask(imageBytes);
/// ```
class SelfieSegmentation with _TfliteModelDisposable {
  @override
  final Interpreter? _itp;
  final CompiledModel? _compiledModel;
  final int _inW;
  final int _inH;
  final int _outChannels;
  final SegmentationConfig _config;
  final SegmentationModel _model;
  bool _delegateFailed = false;

  late final Tensor _inputTensor;
  late final Tensor _outputTensor;
  late final Float32List _inputBuf;
  late final Float32List _outputBuf;
  late final List<List<List<List<double>>>> _input4dCache;
  late final Object _output4dCache;
  late final Float32List _matTensorBuffer;
  late final int _outW;
  late final int _outH;

  SelfieSegmentation._(
    this._itp,
    this._inW,
    this._inH,
    this._outChannels,
    this._config,
    this._model,
  ) : _compiledModel = null;

  SelfieSegmentation._compiled(
    CompiledModel compiledModel,
    this._inW,
    this._inH,
    this._outChannels,
    this._config,
    this._model,
  ) : _itp = null,
      _compiledModel = compiledModel;

  /// Creates and initializes a selfie segmentation model instance.
  ///
  /// This factory method loads the selected segmentation TensorFlow Lite model
  /// from package assets and prepares it for inference.
  ///
  /// [config]: Configuration for model selection, delegates, and output limits.
  /// The [SegmentationConfig.model] field selects which model variant to load.
  ///
  /// Returns a fully initialized [SelfieSegmentation] instance.
  ///
  /// Throws [SegmentationException] if:
  /// - Model file cannot be loaded ([SegmentationError.modelNotFound])
  /// - Interpreter creation fails ([SegmentationError.interpreterCreationFailed])
  /// - Model validation fails ([SegmentationError.unexpectedTensorShape])
  ///
  /// Example:
  /// ```dart
  /// // Default: fast binary model (~244KB)
  /// final segmenter = await SelfieSegmentation.create();
  ///
  /// // Multiclass model with per-class masks (~16MB)
  /// final segmenter = await SelfieSegmentation.create(
  ///   config: SegmentationConfig(model: SegmentationModel.multiclass),
  /// );
  /// ```
  ///
  /// [models] says where the model file comes from. Null uses
  /// [FaceModels.bundled]: the files the app bundled with
  /// `dart run face_detection_tflite:download_models`. A file that cannot be
  /// loaded throws a [FaceModelException].
  static Future<SelfieSegmentation> create({
    SegmentationConfig config = const SegmentationConfig(),
    FaceModels? models,
  }) async {
    final effectiveModel = config.model;
    final modelFile = segmentationModelFile(effectiveModel);
    registerFaceModelNotice();
    final Uint8List bytes = await (models ?? FaceModels.bundled()).load(
      modelFile,
    );

    final obj = await _createWithLoader(
      config: config,
      loadInterpreter: (options) async =>
          Interpreter.fromBuffer(bytes, options: options),
      loadErrorCode: SegmentationError.modelNotFound,
      loadErrorPrefix: 'Failed to load model $modelFile',
    );
    await obj._initializeTensors();
    return obj;
  }

  /// Creates a selfie segmentation model from pre-loaded model bytes.
  ///
  /// This is primarily used by [FaceDetector] to initialize models
  /// in a background isolate where asset loading is not available.
  /// The [IsolateInterpreter] is skipped since the model is already running
  /// inside a background isolate.
  ///
  /// [modelBytes]: Raw TFLite model file contents.
  /// [config]: Configuration for model selection, delegates, and output limits.
  /// The [SegmentationConfig.model] field must match the model contained in [modelBytes].
  ///
  /// Example:
  /// ```dart
  /// final bytes = await FaceModels.bundled().load('selfie_segmenter.tflite');
  /// final segmenter = await SelfieSegmentation.createFromBuffer(bytes);
  /// ```
  static Future<SelfieSegmentation> createFromBuffer(
    Uint8List modelBytes, {
    SegmentationConfig config = const SegmentationConfig(),
  }) async {
    final obj = await _createWithLoader(
      config: config,
      loadInterpreter: (options) =>
          Interpreter.fromBuffer(modelBytes, options: options),
      loadErrorCode: SegmentationError.interpreterCreationFailed,
      loadErrorPrefix: 'Failed to create interpreter from buffer',
    );
    await obj._initializeTensors(useIsolateInterpreter: false);
    return obj;
  }

  /// Creates a selfie segmentation model backed by LiteRT CompiledModel.
  ///
  /// All variants compile, including the binary general/landscape models
  /// built on the `Convolution2DTransposeBias` custom op (verified to match
  /// the Interpreter output on macOS arm64). Should a platform's LiteRT
  /// runtime reject a model, this throws a [SegmentationException]; callers
  /// that need guaranteed availability should fall back to
  /// [createFromBuffer], as [FaceDetector]'s segmentation isolate does.
  static Future<SelfieSegmentation> createCompiledFromBuffer(
    Uint8List modelBytes, {
    SegmentationConfig config = const SegmentationConfig(),
    Set<Accelerator> accelerators = const {Accelerator.gpu, Accelerator.cpu},
    Precision precision = Precision.fp32,
  }) async {
    final effectiveModel = config.model;
    final inW = _segmentationInputWidth;
    final inH = _inputHeightFor(effectiveModel);
    final outChannels = _expectedOutputChannels(effectiveModel);

    final CompiledModel compiledModel;
    try {
      compiledModel = compiledModelFromBufferAuto(
        modelBytes,
        accelerators: accelerators,
        precision: precision,
        onGpuFallback: _onGpuFallback,
      );
    } catch (e) {
      throw SegmentationException(
        SegmentationError.interpreterCreationFailed,
        'Failed to compile ${effectiveModel.name} segmentation model: $e',
        e,
      );
    }
    final obj = SelfieSegmentation._compiled(
      compiledModel,
      inW,
      inH,
      outChannels,
      config,
      effectiveModel,
    );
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
    if (compiledModel.inputCount != 1) {
      throw SegmentationException(
        SegmentationError.unexpectedTensorShape,
        'Compiled ${_model.name} segmentation expects one input tensor; got '
        '${compiledModel.inputCount}.',
      );
    }
    final int inFloats = compiledFloatCount(
      compiledModel.inputByteSizes.single,
      label: 'Compiled ${_model.name} segmentation input[0]',
    );
    if (inFloats != _inH * _inW * 3) {
      throw SegmentationException(
        SegmentationError.unexpectedTensorShape,
        'Compiled ${_model.name} segmentation input has $inFloats floats; '
        'expected [1, $_inH, $_inW, 3].',
      );
    }
    if (compiledModel.outputCount < 1) {
      throw SegmentationException(
        SegmentationError.unexpectedTensorShape,
        'Compiled ${_model.name} segmentation has no outputs.',
      );
    }
    final int outFloats = compiledFloatCount(
      compiledModel.outputByteSizes[0],
      label: 'Compiled ${_model.name} segmentation output[0]',
    );
    if (outFloats != _inH * _inW * _outChannels) {
      throw SegmentationException(
        SegmentationError.unexpectedTensorShape,
        'Compiled ${_model.name} segmentation output has $outFloats floats; '
        'expected [1, $_inH, $_inW, $_outChannels].',
      );
    }
    _outW = _inW;
    _outH = _inH;
    _matTensorBuffer = Float32List(_inW * _inH * 3);
  }

  /// Shared factory logic for [create] and [createFromBuffer].
  ///
  /// Handles delegate setup, fallback retry, validation, and tensor resize.
  /// Returns a [SelfieSegmentation] instance ready for [_initializeTensors].
  static Future<SelfieSegmentation> _createWithLoader({
    required SegmentationConfig config,
    required FutureOr<Interpreter> Function(InterpreterOptions) loadInterpreter,
    required SegmentationError loadErrorCode,
    required String loadErrorPrefix,
  }) async {
    final effectiveModel = config.model;
    final inW = _segmentationInputWidth;
    final inH = _inputHeightFor(effectiveModel);
    final outChannels = _expectedOutputChannels(effectiveModel);

    Delegate? delegate;
    InterpreterOptions options;
    bool delegateFailed = false;

    try {
      final result = InterpreterFactory.create(
        config.performanceConfig,
        addMediaPipeCustomOps: true,
      );
      options = result.$1;
      delegate = result.$2;
    } catch (e) {
      throw SegmentationException(
        SegmentationError.interpreterCreationFailed,
        'Failed to create interpreter options: $e',
        e,
      );
    }

    Interpreter itp;
    try {
      itp = await loadInterpreter(options);
    } catch (e) {
      if (delegate != null) {
        delegate.delete();
        delegate = null;
        delegateFailed = true;

        options = InterpreterOptions();
        options.addMediaPipeCustomOps();
        options.threads = config.performanceConfig.numThreads ?? 4;

        try {
          itp = await loadInterpreter(options);
        } catch (retryError) {
          throw SegmentationException(
            loadErrorCode,
            '$loadErrorPrefix (even after delegate fallback): $retryError',
            retryError,
          );
        }
      } else {
        throw SegmentationException(loadErrorCode, '$loadErrorPrefix: $e', e);
      }
    }

    if (config.validateModel) {
      _validateModel(itp, effectiveModel);
    }

    itp.resizeInputTensor(0, [1, inH, inW, 3]);
    itp.allocateTensors();

    final obj = SelfieSegmentation._(
      itp,
      inW,
      inH,
      outChannels,
      config,
      effectiveModel,
    );
    obj._delegate = delegate;
    obj._delegateFailed = delegateFailed;
    return obj;
  }

  /// Shared tensor initialization logic.
  ///
  /// When [useIsolateInterpreter] is false, inference runs directly via
  /// `_itp.invoke()` instead of spawning a nested isolate. This should be
  /// used when the model is already running inside a background isolate.
  Future<void> _initializeTensors({bool useIsolateInterpreter = true}) async {
    final Interpreter itp = _itp!;
    _inputTensor = itp.getInputTensor(0);
    _outputTensor = itp.getOutputTensor(0);
    _inputBuf = _inputTensor.asFloat32View();
    _outputBuf = _outputTensor.asFloat32View();

    final outShape = _outputTensor.shape;
    _outH = outShape.length >= 2 ? outShape[1] : _inH;
    _outW = outShape.length >= 3 ? outShape[2] : _inW;

    _input4dCache = createNHWCTensor4D(_inH, _inW);

    _output4dCache = allocTensorShape(outShape);

    _matTensorBuffer = Float32List(_inW * _inH * 3);

    if (useIsolateInterpreter && _config.useIsolate) {
      _iso = await InterpreterFactory.createIsolateIfNeeded(itp, _delegate);
    }
  }

  /// Validates model tensor shapes match expected shapes for the given model variant.
  static void _validateModel(Interpreter itp, SegmentationModel model) {
    final inputShape = itp.getInputTensor(0).shape;
    final outputShape = itp.getOutputTensor(0).shape;
    final expectedChannels = _expectedOutputChannels(model);

    if (inputShape.length != 4 || inputShape[3] != 3) {
      throw SegmentationException(
        SegmentationError.unexpectedTensorShape,
        'Expected input shape [1, H, W, 3] for ${model.name} model, got $inputShape',
      );
    }

    if (outputShape.length != 4 || outputShape[3] != expectedChannels) {
      throw SegmentationException(
        SegmentationError.unexpectedTensorShape,
        'Expected output channels=$expectedChannels for ${model.name} model, got $outputShape',
      );
    }
  }

  /// Number of output channels (1 for binary models, 6 for multiclass).
  int get outputChannels => _outChannels;

  /// The segmentation model variant in use.
  SegmentationModel get model => _model;

  /// Model input width in pixels.
  int get inputWidth => _inW;

  /// Model input height in pixels.
  int get inputHeight => _inH;

  /// Output mask width (may differ from input due to model architecture).
  int get outputWidth => _outW;

  /// Output mask height.
  int get outputHeight => _outH;

  /// Whether this instance has been disposed.
  ///
  /// After disposal, inference methods will throw [StateError].
  bool get isDisposed => _disposed;

  /// Whether GPU delegate failed during inference.
  ///
  /// Check this after inference to detect GPU compatibility issues.
  /// Note: This does not indicate automatic fallback - the model continues
  /// to use whatever delegate was configured at creation time.
  bool get hasGpuDelegateFailed => _delegateFailed;

  /// Current configuration.
  SegmentationConfig get config => _config;

  /// Segments an image to separate foreground (person) from background.
  ///
  /// The [image] parameter is a [cv.Mat] in BGR or BGRA format.
  /// It is NOT disposed by this method -- caller is responsible for disposal.
  ///
  /// The optional [buffer] parameter allows reusing a pre-allocated Float32List
  /// for the tensor conversion to reduce GC pressure.
  ///
  /// Returns a [SegmentationMask] with per-pixel probabilities at model output resolution.
  ///
  /// Throws [SegmentationException] on:
  /// - Empty Mat ([SegmentationError.imageDecodeFailed])
  /// - Image smaller than 16x16, or too thin to scale to the model's input
  ///   ([SegmentationError.imageTooSmall])
  /// - Inference failure ([SegmentationError.inferenceFailed])
  ///
  /// Example:
  /// ```dart
  /// final mat = cv.imdecode(bytes, cv.IMREAD_COLOR);
  /// final mask = await segmenter.call(mat);
  /// mat.dispose();
  /// ```
  Future<SegmentationMask> call(cv.Mat image, {Float32List? buffer}) async {
    if (_disposed) {
      throw StateError('Cannot use SelfieSegmentation after dispose()');
    }

    if (image.isEmpty) {
      throw SegmentationException(
        SegmentationError.imageDecodeFailed,
        'Input Mat is empty',
      );
    }

    if (image.cols < kMinSegmentationInputSize ||
        image.rows < kMinSegmentationInputSize) {
      throw SegmentationException(
        SegmentationError.imageTooSmall,
        'Mat ${image.cols}x${image.rows} is smaller than minimum '
        '${kMinSegmentationInputSize}x$kMinSegmentationInputSize',
      );
    }
    if (!_canLetterbox(image.cols, image.rows, _inW, _inH)) {
      throw SegmentationException(
        SegmentationError.imageTooSmall,
        'Mat ${image.cols}x${image.rows} is too thin to scale to ${_inW}x$_inH',
      );
    }

    final ImageTensor pack = convertImageToTensor(
      image,
      outW: _inW,
      outH: _inH,
      buffer: buffer ?? _matTensorBuffer,
    );

    final CompiledModel? compiledModel = _compiledModel;
    if (compiledModel != null) {
      // Copying runAsync is the official LiteRT pattern for host-side data
      // (the C++ Write/Read API is lock+memcpy+unlock); the Metal accelerator
      // only supports MetalBufferPacked tensor buffers, so host zero-copy is
      // not available on the GPU path.
      final Float32List rawOutput;
      try {
        final List<Float32List> outputs = await compiledModel.runAsync([
          pack.tensorNHWC,
        ]);
        rawOutput = outputs[0];
      } catch (e) {
        throw SegmentationException(
          SegmentationError.inferenceFailed,
          'Inference failed: $e',
          e,
        );
      }
      return _buildMask(rawOutput, image.cols, image.rows, pack.padding);
    }

    final Float32List rawOutput;
    try {
      if (_iso == null) {
        _inputBuf.setAll(0, pack.tensorNHWC);
        _itp!.invoke();
        rawOutput = Float32List.fromList(_outputBuf);
      } else {
        fillNHWC4D(pack.tensorNHWC, _input4dCache, _inH, _inW);
        final List<List<List<List<List<double>>>>> inputs = [_input4dCache];

        final Map<int, Object> outputs = <int, Object>{0: _output4dCache};

        await _iso!.runForMultipleInputs(inputs, outputs);
        rawOutput = flattenDynamicTensor(outputs[0]);
      }
    } catch (e) {
      if (!_delegateFailed && _delegate != null) {
        _delegateFailed = true;
      }
      throw SegmentationException(
        SegmentationError.inferenceFailed,
        'Inference failed: $e',
        e,
      );
    }

    return _buildMask(rawOutput, image.cols, image.rows, pack.padding);
  }

  /// Segments an image from encoded bytes (JPEG, PNG, etc.).
  ///
  /// Decodes [imageBytes] to a [cv.Mat], runs segmentation, and disposes
  /// the intermediate Mat automatically.
  ///
  /// Example:
  /// ```dart
  /// final mask = await segmenter.callFromBytes(imageBytes);
  /// ```
  Future<SegmentationMask> callFromBytes(
    Uint8List imageBytes, {
    Float32List? buffer,
  }) async {
    final cv.Mat mat;
    try {
      mat = _decodeImageBytes(imageBytes);
    } catch (e) {
      throw SegmentationException(
        SegmentationError.imageDecodeFailed,
        'Failed to decode image bytes with OpenCV (length: ${imageBytes.length}): $e',
        e,
      );
    }

    if (mat.isEmpty) {
      throw SegmentationException(
        SegmentationError.imageDecodeFailed,
        'Failed to decode image bytes (length: ${imageBytes.length})',
      );
    }

    try {
      return await call(mat, buffer: buffer);
    } finally {
      mat.dispose();
    }
  }

  /// Builds the appropriate mask type based on the active model.
  ///
  /// For binary models (general/landscape): copies single-channel sigmoid output.
  /// For multiclass: computes softmax, returns [MulticlassSegmentationMask].
  SegmentationMask _buildMask(
    Float32List rawOutput,
    int originalWidth,
    int originalHeight,
    List<double> padding,
  ) {
    if (_model == SegmentationModel.multiclass) {
      final classProbs = _computeClassProbabilities(rawOutput, _outW, _outH);
      final int numPixels = _outW * _outH;
      final personMask = _buildPersonMask(rawOutput, numPixels, classProbs);
      return MulticlassSegmentationMask(
        data: personMask,
        width: _outW,
        height: _outH,
        originalWidth: originalWidth,
        originalHeight: originalHeight,
        padding: padding,
        classData: classProbs,
      );
    } else {
      final int numPixels = _outW * _outH;
      final personMask = _buildPersonMask(rawOutput, numPixels, null);
      return SegmentationMask(
        data: personMask,
        width: _outW,
        height: _outH,
        originalWidth: originalWidth,
        originalHeight: originalHeight,
        padding: padding,
      );
    }
  }

  /// Computes per-pixel softmax probabilities for all 6 multiclass channels.
  ///
  /// Returns Float32List of length width * height * 6, with per-pixel
  /// probabilities in channel order: background, hair, bodySkin, faceSkin, clothes, other.
  static Float32List _computeClassProbabilities(
    Float32List rawOutput,
    int width,
    int height,
  ) {
    final int numPixels = width * height;
    final result = Float32List(numPixels * 6);

    for (int i = 0; i < numPixels; i++) {
      final int base = i * 6;

      final double l0 = rawOutput[base];
      final double l1 = rawOutput[base + 1];
      final double l2 = rawOutput[base + 2];
      final double l3 = rawOutput[base + 3];
      final double l4 = rawOutput[base + 4];
      final double l5 = rawOutput[base + 5];

      double maxLogit = l0;
      if (l1 > maxLogit) maxLogit = l1;
      if (l2 > maxLogit) maxLogit = l2;
      if (l3 > maxLogit) maxLogit = l3;
      if (l4 > maxLogit) maxLogit = l4;
      if (l5 > maxLogit) maxLogit = l5;

      final double e0 = math.exp(l0 - maxLogit);
      final double e1 = math.exp(l1 - maxLogit);
      final double e2 = math.exp(l2 - maxLogit);
      final double e3 = math.exp(l3 - maxLogit);
      final double e4 = math.exp(l4 - maxLogit);
      final double e5 = math.exp(l5 - maxLogit);

      final double sumExp = e0 + e1 + e2 + e3 + e4 + e5;

      result[base] = e0 / sumExp;
      result[base + 1] = e1 / sumExp;
      result[base + 2] = e2 / sumExp;
      result[base + 3] = e3 / sumExp;
      result[base + 4] = e4 / sumExp;
      result[base + 5] = e5 / sumExp;
    }

    return result;
  }

  /// Builds the per-pixel person mask from raw output.
  ///
  /// If [classProbs] is provided (multiclass), uses `1 - background` probability.
  /// Otherwise (binary), copies the raw sigmoid output directly.
  static Float32List _buildPersonMask(
    Float32List rawOutput,
    int numPixels,
    Float32List? classProbs,
  ) {
    final personMask = Float32List(numPixels);
    if (classProbs != null) {
      for (int i = 0; i < numPixels; i++) {
        personMask[i] = 1.0 - classProbs[i * 6];
      }
    } else {
      for (int i = 0; i < numPixels; i++) {
        personMask[i] = rawOutput[i];
      }
    }
    return personMask;
  }

  /// Releases all TensorFlow Lite resources held by this model.
  ///
  /// Call this when you're done using the segmentation model to free up memory.
  /// After calling dispose, this instance cannot be used for inference.
  ///
  /// It is safe to call dispose multiple times.
  ///
  /// **Important:** If you are switching models (disposing one and immediately
  /// creating another), prefer [disposeAsync] which ensures the background
  /// isolate is fully terminated before freeing the native interpreter.
  void dispose() {
    if (_disposed) return;
    _compiledModel?.close();
    _doDispose();
  }

  /// Asynchronously releases all resources, ensuring the background isolate
  /// is fully terminated before freeing the native interpreter.
  ///
  /// Prefer this over [dispose] when switching models or when you can await
  /// the cleanup. This prevents native crashes caused by the interpreter
  /// being freed while the background isolate still references it.
  ///
  /// It is safe to call this multiple times.
  Future<void> disposeAsync() async {
    if (_disposed) return;
    _compiledModel?.close();
    await _doDisposeAsync();
  }
}

/// Test-only: exposes the private class-probability computation for unit tests.
@visibleForTesting
Float32List testComputeClassProbabilities(
  Float32List rawOutput,
  int width,
  int height,
) => SelfieSegmentation._computeClassProbabilities(rawOutput, width, height);

/// Test-only: exposes the private model-file mapping for unit tests.
@visibleForTesting
String testModelFileFor(SegmentationModel model) =>
    segmentationModelFile(model);

/// Test-only: exposes the private input-width for unit tests.
@visibleForTesting
int testInputWidthFor(SegmentationModel model) => _segmentationInputWidth;

/// Test-only: exposes the private input-height mapping for unit tests.
@visibleForTesting
int testInputHeightFor(SegmentationModel model) => _inputHeightFor(model);

/// Test-only: exposes the private expected-output-channel mapping for unit tests.
@visibleForTesting
int testExpectedOutputChannels(SegmentationModel model) =>
    _expectedOutputChannels(model);
