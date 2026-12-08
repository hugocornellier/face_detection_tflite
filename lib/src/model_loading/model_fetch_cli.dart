/// The `download_models` command shared by every package: downloads chosen
/// model files into the app's asset folder at build time.
///
/// Pure Dart with `dart:io`; never imported by the package's runtime code,
/// only by its `bin/download_models.dart`.
library;

import 'dart:io';
import 'dart:math';
import 'dart:typed_data';

import 'package:http/http.dart' as http;

import 'model_fetch.dart';
import 'model_release.dart';

/// Exit code for success.
const int cliExitOk = 0;

/// Exit code when a file could not be downloaded, verified or written.
const int cliExitFailure = 1;

/// Exit code for invalid command-line arguments (sysexits `EX_USAGE`).
const int cliExitUsage = 64;

/// Runs the `download_models` command for [release] with [arguments] and
/// returns its exit code: [cliExitOk], [cliExitFailure] or [cliExitUsage].
///
/// [httpClient], [out], [err], [workingDirectory] and [retryDelay] exist for
/// tests; by default the command uses a fresh client, stdout, stderr, the
/// current directory and a one second first retry delay.
Future<int> runModelFetchCli(
  List<String> arguments,
  ModelRelease release, {
  http.Client? httpClient,
  StringSink? out,
  StringSink? err,
  String? workingDirectory,
  Duration retryDelay = const Duration(seconds: 1),
}) async {
  final stdOut = out ?? stdout;
  final stdErr = err ?? stderr;
  final _Options options;
  try {
    options = _Options.parse(arguments, release);
  } on _UsageError catch (e) {
    stdErr
      ..writeln('Error: ${e.message}')
      ..writeln()
      ..writeln(_usage(release));
    return cliExitUsage;
  }
  if (options.help) {
    stdOut.writeln(_usage(release));
    return cliExitOk;
  }
  if (options.list) {
    _list(release, stdOut);
    return cliExitOk;
  }

  final cwd = workingDirectory ?? Directory.current.path;
  final outDir = _resolve(cwd, options.out ?? release.defaultAssetDirectory);
  final baseUrl = (options.baseUrl ?? release.releaseBaseUrl).replaceFirst(
    RegExp(r'/+$'),
    '',
  );
  if (_assetPath(cwd, outDir).isEmpty) {
    stdErr
      ..writeln(
        'Error: --out must name a folder inside the app, such as '
        '${release.defaultAssetDirectory}, not the app\'s root folder.',
      )
      ..writeln()
      ..writeln(_usage(release));
    return cliExitUsage;
  }
  final fetcher = ModelFetcher(httpClient: httpClient, retryDelay: retryDelay);

  try {
    await Directory(outDir).create(recursive: true);
  } on FileSystemException catch (e) {
    stdErr.writeln('Error: cannot create $outDir: ${e.message}');
    return cliExitFailure;
  }

  final ready = <String>[];
  final failed = <String>[];
  for (final name in options.models) {
    final expected = release.sha256Sums[name]!.toLowerCase();
    final target = File('$outDir${Platform.pathSeparator}$name');
    if (!options.force && await target.exists()) {
      final present = await target.readAsBytes();
      if (sha256Hex(present) == expected) {
        stdOut.writeln('$name: already present, SHA-256 verified, skipped.');
        ready.add(name);
        continue;
      }
      stdOut.writeln('$name: present but its SHA-256 differs, downloading.');
    }
    final uri = Uri.parse('$baseUrl/${Uri.encodeComponent(name)}');
    stdOut.writeln('$name: downloading ${_size(release.sizes[name])}from $uri');
    try {
      final bytes = await fetcher.fetch(name, uri, expectedSha256: expected);
      await _writeAtomically(target, bytes);
      stdOut.writeln('$name: ${_size(bytes.length)}written, SHA-256 verified.');
      ready.add(name);
    } on ModelFetchFailure catch (e) {
      stdErr.writeln('Error: $name: ${e.message}');
      failed.add(name);
    } on FileSystemException catch (e) {
      stdErr.writeln('Error: $name: cannot write ${target.path}: ${e.message}');
      failed.add(name);
    }
  }

  if (ready.isNotEmpty) {
    final assetDir = _assetPath(cwd, outDir);
    stdOut
      ..writeln()
      ..writeln('Add the models to your app\'s pubspec.yaml:')
      ..writeln()
      ..writeln('flutter:')
      ..writeln('  assets:');
    for (final name in ready) {
      stdOut.writeln('    - $assetDir/$name');
    }
    if (ready.length > 1) {
      stdOut
        ..writeln()
        ..writeln('(or list the whole folder: `    - $assetDir/`)');
    }
    final directoryArgument = assetDir == release.defaultAssetDirectory
        ? ''
        : "directory: '$assetDir'";
    stdOut
      ..writeln()
      ..writeln('and load them with:')
      ..writeln()
      ..writeln(
        '  loadModelBytes: ${release.assetLoaderClassName}($directoryArgument).call,',
      );
    if (!_isInside(cwd, outDir)) {
      stdOut
        ..writeln()
        ..writeln(
          'Note: $outDir is outside the current folder; Flutter asset paths '
          'are relative to the app\'s root folder, so run this command there.',
        );
    }
  }
  if (failed.isNotEmpty) {
    stdErr.writeln(
      '\n${failed.length} of ${options.models.length} model file(s) failed: '
      '${failed.join(', ')}',
    );
    return cliExitFailure;
  }
  return cliExitOk;
}

final Random _random = Random();

/// Writes [bytes] to a unique `.part` file next to [target] and renames it
/// into place, so [target] is never left truncated.
Future<void> _writeAtomically(File target, Uint8List bytes) async {
  final suffix = _random.nextInt(1 << 32).toRadixString(16);
  final part = File('${target.path}.$pid.$suffix.part');
  try {
    await part.writeAsBytes(bytes, flush: true);
    await part.rename(target.path);
  } finally {
    if (await part.exists()) await part.delete();
  }
}

void _list(ModelRelease release, StringSink out) {
  final names = release.modelFiles;
  final width = names.fold<int>(0, (w, n) => max(w, n.length));
  out.writeln(
    'Model files of the ${release.releaseTag} release of '
    '${release.packageName} (${release.releaseBaseUrl}):',
  );
  out.writeln();
  for (final name in names) {
    final description = release.descriptions[name] ?? '';
    out.writeln(
      '${name.padRight(width)}  ${_size(release.sizes[name]).padLeft(9)}  '
      '$description',
    );
    out.writeln('${''.padRight(width)}  sha256 ${release.sha256Sums[name]}');
  }
  out.writeln();
  out.writeln(
    'Bundle some: dart run ${release.packageName}:download_models '
    '--models ${names.first}${names.length > 1 ? ',${names[1]}' : ''}',
  );
}

/// "27.7 MB " style size with a trailing space, or "" when unknown.
String _size(int? bytes) {
  if (bytes == null) return '';
  if (bytes >= 1000000) return '${(bytes / 1000000).toStringAsFixed(1)} MB ';
  if (bytes >= 1000) return '${(bytes / 1000).toStringAsFixed(1)} kB ';
  return '$bytes B ';
}

String _usage(ModelRelease release) {
  final p = release.packageName;
  return '''
Downloads model files of $p from its ${release.releaseTag} GitHub release
into your app's assets, so the app can bundle them and work offline.
Run it from your app's root folder.

Usage:
  dart run $p:download_models --list
  dart run $p:download_models --models <file>[,<file>...] [--out <dir>] [--force]
  dart run $p:download_models --all [--out <dir>] [--force]

Options:
  --list            List every model file with its size, SHA-256 and use.
  --models <files>  Comma-separated model files to download.
  --all             Download every model file.
  --out <dir>       Destination folder (default: ${release.defaultAssetDirectory}).
  --force           Download again even if a verified copy is present.
  --base-url <url>  Download from a mirror of the release instead.
  -h, --help        Show this help.

Files already present with the right SHA-256 are skipped. Every download is
checked against its SHA-256. The exit code is 0 on success, 1 when a file
failed and 64 for invalid arguments.''';
}

/// Resolves [path] against [cwd] unless it is absolute.
String _resolve(String cwd, String path) {
  final absolute =
      path.startsWith('/') ||
      path.startsWith(r'\') ||
      RegExp(r'^[A-Za-z]:[\\/]').hasMatch(path);
  final joined = absolute ? path : '$cwd${Platform.pathSeparator}$path';
  return joined.replaceFirst(RegExp(r'[\\/]+$'), '');
}

bool _isInside(String cwd, String path) {
  final base = cwd.replaceFirst(RegExp(r'[\\/]+$'), '');
  return path == base ||
      path.startsWith('$base/') ||
      path.startsWith('$base\\');
}

/// The Flutter asset path of [outDir]: relative to [cwd] with forward
/// slashes when inside it ('' for [cwd] itself, which is refused), else
/// [outDir] as is with forward slashes.
String _assetPath(String cwd, String outDir) {
  if (!_isInside(cwd, outDir)) return outDir.replaceAll(r'\', '/');
  final base = cwd.replaceFirst(RegExp(r'[\\/]+$'), '');
  final relative = outDir == base ? '' : outDir.substring(base.length + 1);
  return relative
      .replaceAll(r'\', '/')
      .split('/')
      .where((s) => s.isNotEmpty && s != '.')
      .join('/');
}

class _UsageError implements Exception {
  const _UsageError(this.message);

  final String message;
}

class _Options {
  _Options({
    required this.models,
    required this.list,
    required this.help,
    required this.force,
    this.out,
    this.baseUrl,
  });

  final List<String> models;
  final bool list;
  final bool help;
  final bool force;
  final String? out;
  final String? baseUrl;

  static _Options parse(List<String> arguments, ModelRelease release) {
    final requested = <String>[];
    var all = false;
    var list = false;
    var help = false;
    var force = false;
    var sawModels = false;
    String? out;
    String? baseUrl;

    for (var i = 0; i < arguments.length; i++) {
      final argument = arguments[i];
      final equals = argument.indexOf('=');
      final name = argument.startsWith('--') && equals > 0
          ? argument.substring(0, equals)
          : argument;
      String value() {
        if (argument.startsWith('--') && equals > 0) {
          return argument.substring(equals + 1);
        }
        if (i + 1 >= arguments.length || arguments[i + 1].startsWith('-')) {
          throw _UsageError('$name needs a value.');
        }
        return arguments[++i];
      }

      switch (name) {
        case '--models':
          sawModels = true;
          requested.addAll(
            value().split(',').map((s) => s.trim()).where((s) => s.isNotEmpty),
          );
        case '--all':
          all = true;
        case '--list':
          list = true;
        case '--force':
          force = true;
        case '--out':
          out = value();
          if (out.isEmpty) throw const _UsageError('--out needs a value.');
        case '--base-url':
          baseUrl = value();
        case '-h' || '--help':
          help = true;
        default:
          throw _UsageError('Unknown argument "$argument".');
      }
    }

    if (help || list) {
      return _Options(models: const [], list: list, help: help, force: force);
    }
    if (all && sawModels) {
      throw const _UsageError('Pass either --models or --all, not both.');
    }
    if (!all && !sawModels) {
      throw const _UsageError(
        'Choose the models: --models <file>[,<file>...] or --all '
        '(see --list).',
      );
    }
    if (sawModels && requested.isEmpty) {
      throw const _UsageError('--models needs at least one file name.');
    }
    final unknown = [
      for (final name in requested)
        if (!release.sha256Sums.containsKey(name)) name,
    ];
    if (unknown.isNotEmpty) {
      throw _UsageError(
        'Not a model file of ${release.packageName}: ${unknown.join(', ')}. '
        'Known files: ${release.modelFiles.join(', ')}.',
      );
    }
    final models = all
        ? release.modelFiles
        : <String>{...requested}.toList(growable: false);
    return _Options(
      models: models,
      list: false,
      help: false,
      force: force,
      out: out,
      baseUrl: baseUrl,
    );
  }
}
