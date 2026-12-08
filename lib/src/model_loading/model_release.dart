/// The package-specific facts about a package's model files.
///
/// Pure Dart (no Flutter import), so the build-time `download_models`
/// command and the runtime loaders share one table.
library;

/// One package's model release: where its files are hosted and what they
/// are.
///
/// Every package declares one constant instance in its generated
/// `<package>_model_release.dart`; nothing else in the shared core knows
/// which package it serves.
class ModelRelease {
  /// Creates a release description. A package declares it as `const`.
  const ModelRelease({
    required this.packageName,
    required this.classPrefix,
    required this.releaseTag,
    required this.releaseBaseUrl,
    required this.webBaseUrl,
    required this.sha256Sums,
    this.sizes = const <String, int>{},
    this.descriptions = const <String, String>{},
    this.releaseOnlyFiles = const <String>{},
  });

  /// The Dart package name, such as `pose_detection`.
  final String packageName;

  /// The prefix of the package's public class names, such as `Pose` for
  /// `PoseModelDownloader`.
  final String classPrefix;

  /// The GitHub release tag that holds the model files, such as
  /// `models-v1`. Also names the runtime cache, so a new tag never reads
  /// files of an old one.
  final String releaseTag;

  /// Base URL of the release assets; used on native platforms and by the
  /// `download_models` command.
  final String releaseBaseUrl;

  /// Base URL of a CORS-enabled copy of the same files; used on the web.
  final String webBaseUrl;

  /// Expected SHA-256 (lowercase hex) of every model file of the release.
  final Map<String, String> sha256Sums;

  /// Size in bytes of every model file, for listings.
  final Map<String, int> sizes;

  /// One line per model file: what it is for and which option needs it.
  final Map<String, String> descriptions;

  /// Files that exist only as release assets and therefore cannot be
  /// fetched from [webBaseUrl].
  final Set<String> releaseOnlyFiles;

  /// Every model file name, sorted.
  List<String> get modelFiles => sha256Sums.keys.toList()..sort();

  /// The app asset folder that the `download_models` command writes to and
  /// that the asset loader reads from by default: `assets/<packageName>/models`.
  String get defaultAssetDirectory => 'assets/$packageName/models';

  /// The name of the package's public downloader class.
  String get downloaderClassName => '${classPrefix}ModelDownloader';

  /// The name of the package's public asset loader class.
  String get assetLoaderClassName => '${classPrefix}ModelAssetLoader';

  /// The command that bundles [modelFileNames] into the app's assets, run
  /// from the app's root folder. [directory] adds `--out` when it is not
  /// [defaultAssetDirectory].
  String downloadCommand(Iterable<String> modelFileNames, {String? directory}) {
    final out = directory == null || directory == defaultAssetDirectory
        ? ''
        : ' --out $directory';
    return 'dart run $packageName:download_models '
        '--models ${modelFileNames.join(',')}$out';
  }
}

/// Throws an [ArgumentError] unless [modelFileName] is a bare file name such
/// as `model.tflite` (no folder, not empty, not `.` or `..`).
void checkModelFileName(String modelFileName) {
  if (modelFileName.isEmpty ||
      modelFileName == '.' ||
      modelFileName == '..' ||
      modelFileName.contains('/') ||
      modelFileName.contains(r'\')) {
    throw ArgumentError.value(
      modelFileName,
      'modelFileName',
      'Must be a bare file name such as "model.tflite"',
    );
  }
}
