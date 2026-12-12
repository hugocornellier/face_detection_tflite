/// What a package's model files are, where they are hosted and which API
/// uses need which file.
///
/// Pure Dart, shared by the runtime loader and the `download_models`
/// command. A package's manifest is generated (see `gen_wrapper.py`); a
/// package that uses another package's models lists those files too, each
/// with its owner's hosts.
library;

/// One place that serves model files: `<base>/<file name>`.
class ModelHost {
  /// Creates a host.
  const ModelHost({required this.id, required this.label, required this.base});

  /// The role of the host, shared by every package: `github` or
  /// `huggingface`. Used to map a host an app configures for one package to
  /// the same kind of host of another package (see [ModelManifest.sources]).
  final String id;

  /// A short name for messages: `GitHub`, `Hugging Face`.
  final String label;

  /// The folder URL, without a trailing slash.
  final String base;
}

/// One model file with its checksum, size and hosts.
class ModelFile {
  /// Creates a model file entry.
  const ModelFile({
    required this.name,
    required this.sizeBytes,
    required this.sha256,
    required this.description,
    required this.package,
    required this.version,
    required this.nativeHosts,
    required this.webHosts,
    this.bundledDirectory,
  });

  /// The file name, such as `detector.tflite`.
  final String name;

  /// The exact size in bytes.
  final int sizeBytes;

  /// The lowercase hex SHA-256 of the file.
  final String sha256;

  /// What the file is used for, in one line.
  final String description;

  /// The package that publishes the file (its cache folder and hosts).
  final String package;

  /// The release tag the file belongs to, such as `models-v1`.
  final String version;

  /// The default hosts on Android, iOS, macOS, Windows and Linux, in order.
  final List<ModelHost> nativeHosts;

  /// The default hosts on the web, in order. Every one of them sends CORS
  /// headers.
  final List<ModelHost> webHosts;

  /// The app asset folder this file is bundled in by default, or null for
  /// the manifest's [ModelManifest.bundledDirectory].
  ///
  /// A file a package uses from another package lives in its owner's folder,
  /// such as `assets/<owner package>/models`, so an app that uses both packages bundles it once.
  final String? bundledDirectory;

  /// The default hosts on the current kind of platform.
  List<ModelHost> hostsFor({required bool web}) => web ? webHosts : nativeHosts;
}

/// Where one download attempt goes.
class ModelSource {
  /// Creates a source.
  const ModelSource(this.label, this.uri);

  /// A short name of the host for messages.
  final String label;

  /// The URL of the file.
  final Uri uri;

  @override
  String toString() => '$label $uri';
}

/// A package's model files, hosts and usage map.
class ModelManifest {
  /// Creates a manifest.
  const ModelManifest({
    required this.package,
    required this.modelsClass,
    required this.bundledDirectory,
    required this.files,
    required this.usage,
  });

  /// The Dart package, such as `my_package`.
  final String package;

  /// The name of the package's models class, such as `MyModels`, for
  /// messages.
  final String modelsClass;

  /// The package's own app asset folder, such as
  /// `assets/my_package/models`: `download_models` writes the
  /// package's own files there and the bundled mode reads them from there.
  /// A file with its own [ModelFile.bundledDirectory] (a file of another
  /// package) uses that folder instead, and this one as a fallback (see
  /// [bundledDirectoryOf]).
  final String bundledDirectory;

  /// Every model file the package can load, including files it uses from
  /// another package.
  final List<ModelFile> files;

  /// Which API uses need which file (for `download_models --auto`).
  final ModelUsage usage;

  /// The entry for [name], or null if the package has no such file.
  ModelFile? file(String name) {
    for (final file in files) {
      if (file.name == name) return file;
    }
    return null;
  }

  /// The entry for [name]; throws [ArgumentError] for an unknown name.
  ModelFile require(String name) {
    final entry = file(name);
    if (entry != null) return entry;
    throw ArgumentError.value(
      name,
      'file',
      'Not a model file of $package. Known files: '
          '${files.map((f) => f.name).join(', ')}',
    );
  }

  /// The default asset folder of the file [name]: its
  /// [ModelFile.bundledDirectory], or else [bundledDirectory].
  String bundledDirectoryOf(String name) {
    final own = require(name).bundledDirectory;
    return own == null ? bundledDirectory : _trimSlash(own);
  }

  /// Every default asset folder of the package's files, [bundledDirectory]
  /// first.
  List<String> get bundledDirectories => List.unmodifiable(<String>{
    bundledDirectory,
    for (final file in files) bundledDirectoryOf(file.name),
  });

  static String _trimSlash(String directory) =>
      directory.replaceFirst(RegExp(r'/+$'), '');

  /// The package's own default hosts (the hosts of its own files), in
  /// order.
  List<String> defaultHosts({required bool web}) {
    final bases = <String>[];
    final own = files.where((f) => f.package == package);
    for (final file in own.isEmpty ? files : own) {
      for (final host in file.hostsFor(web: web)) {
        if (!bases.contains(host.base)) bases.add(host.base);
      }
    }
    return List.unmodifiable(bases);
  }

  /// The command that bundles [names] into the app.
  String downloadCommand(Iterable<String> names) =>
      'dart run $package:download_models --models ${names.join(',')}';

  /// The line the app's pubspec.yaml needs (under `flutter:` `assets:`)
  /// for the package's own folder. See [bundledDirectories] for every
  /// folder.
  String get pubspecAssetLine => '    - $bundledDirectory/';

  /// The URLs to try for [name], in order.
  ///
  /// Without [hosts], these are the file's default hosts for the platform.
  /// With [hosts] (which replace the defaults), each entry is used in order:
  /// - a known host base (any default host of any file in this manifest, on
  ///   any platform) stands for that kind of host (GitHub, Hugging Face) and
  ///   resolves to the file's own host of that kind for the platform; it is
  ///   skipped for a file that kind of host does not carry. So spreading
  ///   `defaultHosts` also works for files of another package, and on the
  ///   web a GitHub release base becomes the CORS-enabled raw URL.
  /// - any other URL is a custom host serving `<url>/<file name>`.
  /// Duplicate URLs are dropped.
  List<ModelSource> sources(
    String name, {
    required bool web,
    List<String>? hosts,
  }) {
    final entry = require(name);
    final result = <ModelSource>[];
    void add(String label, String base) {
      final uri = Uri.parse('$base/${Uri.encodeComponent(name)}');
      if (result.every((s) => s.uri != uri)) {
        result.add(ModelSource(label, uri));
      }
    }

    if (hosts == null) {
      for (final host in entry.hostsFor(web: web)) {
        add(host.label, host.base);
      }
      return result;
    }
    for (final raw in hosts) {
      final base = raw.trim().replaceFirst(RegExp(r'/+$'), '');
      if (base.isEmpty) continue;
      final role = _roleOf(base);
      if (role == null) {
        add(hostLabel(base), base);
        continue;
      }
      for (final host in entry.hostsFor(web: web)) {
        if (host.id == role) add(host.label, host.base);
      }
    }
    return result;
  }

  String? _roleOf(String base) {
    for (final file in files) {
      for (final host in [...file.nativeHosts, ...file.webHosts]) {
        if (host.base == base) return host.id;
      }
    }
    return null;
  }

  /// A short label for a custom host URL: its host name.
  static String hostLabel(String url) {
    final uri = Uri.tryParse(url);
    final host = uri?.host ?? '';
    if (host.isEmpty) return url;
    return uri!.hasPort ? '$host:${uri.port}' : host;
  }
}

/// Which API uses of a package need which model files.
///
/// `download_models --auto` scans an app's Dart code for these identifiers
/// (see `scanModelUsage`).
class ModelUsage {
  /// Creates a usage map.
  const ModelUsage({
    required this.triggers,
    required this.baseFiles,
    this.options = const [],
    this.tokens = const {},
  });

  /// Identifiers whose presence means the app uses the package, usually the
  /// detector class, such as `Detector`.
  final List<String> triggers;

  /// Files every user of the package needs.
  final List<String> baseFiles;

  /// Constructor and method parameters that select files.
  final List<ModelOption> options;

  /// Identifiers (`methodName`, `EnumType.value`) that need files wherever
  /// they appear, such as `getEmbedding` or `DetectorModel.large`.
  final Map<String, List<String>> tokens;
}

/// A named parameter of a trigger's constructors or methods that selects
/// model files, such as `model: DetectorModel.large` or
/// `enableExtra: false`.
class ModelOption {
  /// Creates an option.
  const ModelOption({
    required this.parameter,
    required this.defaultValue,
    required this.values,
    this.enumType,
    this.enabledBy,
  });

  /// The parameter name, such as `extraModel`.
  final String parameter;

  /// The enum type of the parameter, or null for a `bool`.
  final String? enumType;

  /// The value used when the parameter is not passed: an enum value name,
  /// `true` or `false`.
  final String defaultValue;

  /// The files each value needs. For a bool option the keys are `true` and
  /// `false`.
  final Map<String, List<String>> values;

  /// The name of a bool option that must be true for this option to need
  /// any file (for example `extraModel` only matters when `enableExtra` is
  /// true), or null.
  final String? enabledBy;
}
