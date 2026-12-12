/// The app's own data folder on each native platform, found in plain Dart
/// (no plugin), as the root of the default model cache.
///
/// Pure Dart without `dart:io`: every input is a parameter, so the rules
/// are tested for every platform on any platform. `model_cache_io.dart`
/// passes the real values.
library;

/// Where the default cache folder is, and how it was found.
class ModelAppFolder {
  /// Creates a result.
  const ModelAppFolder(this.path, {this.note});

  /// The app's data folder (the cache adds `<package>/<release tag>`).
  final String path;

  /// Set when the usual folder could not be found and [path] is a
  /// fallback: says why.
  final String? note;

  @override
  String toString() => note == null ? path : '$path ($note)';
}

/// The default cache root cannot be found on this device.
class ModelAppFolderException implements Exception {
  /// Creates an exception.
  const ModelAppFolderException(this.message);

  /// Why, and the fix.
  final String message;

  @override
  String toString() => 'ModelAppFolderException: $message';
}

/// Finds the app's data folder, the one `path_provider`'s
/// `getApplicationSupportDirectory()` returns on Android and iOS:
///
/// - iOS: `<app container>/Library/Application Support`, the container
///   being the parent of [systemTemp] (`<container>/tmp`, from `TMPDIR`):
///   `Platform.environment` is always empty on iOS, so `$HOME` is used only
///   when [systemTemp] is not in that layout. A leading `/private` before
///   `/var/` is dropped, as `NSSearchPathForDirectoriesInDomains` does.
/// - Android: the `files` folder next to [systemTemp] (Flutter's
///   `code_cache`), when [systemTemp] is in `/data/user/<n>/<package>/` or
///   `/data/data/<package>/`; otherwise a folder under [systemTemp], with a
///   [ModelAppFolder.note].
/// - macOS: `$HOME/Library/Application Support/<bundle id>`, the id read
///   from `Contents/Info.plist` next to [executable] with [readText] (the
///   executable's name when there is none).
/// - Windows: `%LOCALAPPDATA%\<executable name>`.
/// - Linux: `$XDG_DATA_HOME/<executable name>`, or
///   `$HOME/.local/share/<executable name>`.
///
/// [operatingSystem] is `Platform.operatingSystem`, [environment]
/// `Platform.environment`, [systemTemp] `Directory.systemTemp.path`,
/// [executable] `Platform.resolvedExecutable`. Throws a
/// [ModelAppFolderException] when a needed variable or folder is missing.
ModelAppFolder resolveModelAppFolder({
  required String operatingSystem,
  required Map<String, String> environment,
  required String systemTemp,
  required String executable,
  String? Function(String path)? readText,
}) {
  String need(String name) {
    final value = environment[name];
    if (value == null || value.isEmpty) {
      throw ModelAppFolderException(
        'The default model cache folder cannot be found on '
        '$operatingSystem: \$$name is not set. Pass a writable folder as '
        'cacheDirectory:.',
      );
    }
    return _trimEnd(value);
  }

  switch (operatingSystem) {
    case 'ios':
      final container = _iosContainer(_trimEnd(systemTemp));
      if (container != null) {
        return ModelAppFolder('$container/Library/Application Support');
      }
      final home = environment['HOME'];
      if (home == null || home.isEmpty) {
        throw ModelAppFolderException(
          'The default model cache folder cannot be found on ios: the '
          'temporary folder $systemTemp is not <app container>/tmp and \$HOME '
          'is not set. Pass a writable folder as cacheDirectory:.',
        );
      }
      return ModelAppFolder('${_trimEnd(home)}/Library/Application Support');
    case 'android':
      return _android(_trimEnd(systemTemp));
    case 'macos':
      final id = _bundleId(executable, readText) ?? _exeName(executable);
      return ModelAppFolder('${need('HOME')}/Library/Application Support/$id');
    case 'windows':
      return ModelAppFolder('${need('LOCALAPPDATA')}\\${_exeName(executable)}');
    case 'linux':
      final xdg = environment['XDG_DATA_HOME'];
      // The XDG spec: a relative value is invalid and ignored.
      final base = xdg != null && xdg.startsWith('/')
          ? _trimEnd(xdg)
          : '${need('HOME')}/.local/share';
      return ModelAppFolder('$base/${_exeName(executable)}');
    default:
      // Fuchsia and other dart:io platforms Flutter does not ship.
      final temp = _trimEnd(systemTemp);
      return ModelAppFolder(
        '$temp/model_cache',
        note:
            'no known app folder on $operatingSystem, so the cache is under '
            'the temporary folder $temp',
      );
  }
}

/// The app container holding [systemTemp] (`<container>/tmp`), or null.
String? _iosContainer(String systemTemp) {
  if (!systemTemp.endsWith('/tmp')) return null;
  var container = systemTemp.substring(0, systemTemp.length - 4);
  if (container.isEmpty || container == '/private') return null;
  if (container.startsWith('/private/var/')) {
    container = container.substring('/private'.length);
  }
  return container;
}

final RegExp _androidAppDir = RegExp(
  r'^(/data/user/\d+/[^/]+|/data/data/[^/]+)/[^/]+$',
);

ModelAppFolder _android(String systemTemp) {
  final match = _androidAppDir.firstMatch(systemTemp);
  if (match != null) return ModelAppFolder('${match.group(1)}/files');
  return ModelAppFolder(
    '$systemTemp/model_cache',
    note:
        'the temporary folder $systemTemp is not in /data/user/<n>/<package>/ '
        'or /data/data/<package>/, so the app\'s files folder is unknown and '
        'the cache is under the temporary folder (Android may clear it); '
        'pass cacheDirectory: to choose the folder',
  );
}

/// The executable's file name without a `.exe` extension.
String _exeName(String executable) {
  final name = executable
      .split(RegExp(r'[/\\]'))
      .lastWhere((s) => s.isNotEmpty, orElse: () => 'app');
  return name.toLowerCase().endsWith('.exe')
      ? name.substring(0, name.length - 4)
      : name;
}

/// CFBundleIdentifier of the app bundle holding [executable]
/// (`<App>.app/Contents/MacOS/<exe>`), or null.
String? _bundleId(String executable, String? Function(String path)? read) {
  if (read == null) return null;
  final parts = executable.split('/');
  if (parts.length < 3 || parts[parts.length - 2] != 'MacOS') return null;
  final contents = parts.sublist(0, parts.length - 2).join('/');
  final String? plist;
  try {
    plist = read('$contents/Info.plist');
  } catch (_) {
    return null;
  }
  if (plist == null) return null;
  final match = RegExp(
    r'<key>CFBundleIdentifier</key>\s*<string>([^<]+)</string>',
  ).firstMatch(plist);
  final id = match?.group(1)?.trim();
  if (id == null || id.isEmpty || id.contains('/') || id.contains(r'$')) {
    return null;
  }
  return id;
}

String _trimEnd(String path) =>
    path.length > 1 ? path.replaceFirst(RegExp(r'[/\\]+$'), '') : path;
