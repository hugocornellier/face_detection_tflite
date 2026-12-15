/// The `download_models` command: bundles model files into an app.
///
/// Pure Dart with `dart:io` (no Flutter), so it runs with `dart run`.
library;

import 'dart:io';
import 'dart:math';
import 'dart:typed_data';

import 'model_errors.dart';
import 'model_fetch.dart';
import 'model_http.dart';
import 'model_manifest.dart';
import 'model_usage_scanner.dart';

/// Exit code: every requested file is in place.
const int cliExitOk = 0;

/// Exit code: a file failed, or `--auto` found no use of the package.
const int cliExitFailure = 1;

/// Exit code: invalid arguments.
const int cliExitUsage = 64;

/// Runs `dart run <package>:download_models` with [arguments].
///
/// [workingDirectory] is the app's root folder (default: the current
/// folder). [fetcher] performs every HTTP GET (default:
/// [ModelFetcher.platform], `dart:io`). Returns the exit code.
Future<int> runModelCli(
  List<String> arguments,
  ModelManifest manifest, {
  ModelFetcher? fetcher,
  StringSink? out,
  StringSink? err,
  String? workingDirectory,
  Duration retryDelay = const Duration(seconds: 1),
}) async {
  final stdOut = out ?? stdout;
  final stdErr = err ?? stderr;
  final _Options options;
  try {
    options = _Options.parse(arguments, manifest);
  } on _UsageError catch (e) {
    stdErr
      ..writeln('Error: ${e.message}')
      ..writeln()
      ..writeln(_usage(manifest));
    return cliExitUsage;
  }
  if (options.help) {
    stdOut.writeln(_usage(manifest));
    return cliExitOk;
  }
  if (options.list) {
    _list(manifest, stdOut);
    return cliExitOk;
  }

  final cwd = _trimSeparators(workingDirectory ?? Directory.current.path);
  // With --out every file goes there; without it, each file goes to its
  // default folder (a file of another package to that package's folder).
  final outOption = options.out;
  final outDir = outOption == null ? null : _resolve(cwd, outOption);
  String folderOf(String name) =>
      outDir ?? _resolve(cwd, manifest.bundledDirectoryOf(name));
  // Output names the folder of each file only when files go to several.
  final severalFolders =
      outDir == null && manifest.bundledDirectories.length > 1;
  if (outDir != null && _assetPath(cwd, outDir).isEmpty) {
    stdErr
      ..writeln(
        'Error: --out must name a folder inside the app, such as '
        '${manifest.bundledDirectory}, not the app\'s root folder.',
      )
      ..writeln()
      ..writeln(_usage(manifest));
    return cliExitUsage;
  }

  List<String> models;
  if (options.auto) {
    final scan = await _scanApp(manifest, cwd);
    if (scan == null) {
      stdErr.writeln(
        'Error: no lib/ folder in $cwd. Run this command in your app\'s root '
        'folder, or choose the files with --models or --all (see --list).',
      );
      return cliExitFailure;
    }
    if (!scan.used) {
      stdErr.writeln(
        'Error: no use of ${manifest.usage.triggers.join(' or ')} found in '
        'lib/. Run this command in the root folder of the app that uses '
        '${manifest.package}, or choose the files with --models or --all '
        '(see --list).',
      );
      return cliExitFailure;
    }
    stdOut.writeln('Scanned lib/ for ${manifest.package} API uses (--auto):');
    for (final reason in scan.reasons) {
      stdOut.writeln('  $reason');
    }
    models = scan.files;
    stdOut
      ..writeln('Bundling ${models.length} file(s): ${models.join(', ')}')
      ..writeln('(To choose yourself: --models <file>[,<file>...] or --all.)')
      ..writeln();
  } else {
    models = options.models;
  }

  final downloader = ModelDownloader(fetcher: fetcher, retryDelay: retryDelay);
  final folders = <String>{for (final name in models) folderOf(name)};
  if (outDir != null) folders.add(outDir);
  for (final folder in folders) {
    try {
      await Directory(folder).create(recursive: true);
    } on FileSystemException catch (e) {
      stdErr.writeln('Error: cannot create $folder: ${e.message}');
      return cliExitFailure;
    }
  }

  final ready = <String>[];
  final failed = <String>[];
  for (final name in models) {
    final entry = manifest.require(name);
    final target = File('${folderOf(name)}${Platform.pathSeparator}$name');
    if (!options.force && await target.exists()) {
      final present = await target.readAsBytes();
      if (sha256Hex(present) == entry.sha256.toLowerCase()) {
        // Another package's command may have put it there: same bytes.
        stdOut.writeln('$name: already present, SHA-256 verified, skipped.');
        ready.add(name);
        continue;
      }
      stdOut.writeln('$name: present but its SHA-256 differs, downloading.');
    }
    final sources = manifest.sources(
      name,
      web: false,
      hosts: options.hosts.isEmpty ? null : options.hosts,
    );
    stdOut.writeln(
      '$name: downloading ${_size(entry.sizeBytes)} from '
      '${sources.isEmpty ? '(no host carries it)' : sources.first.uri}',
    );
    try {
      final bytes = await downloader.fetch(entry, sources);
      await _writeAtomically(target, bytes);
      final where = severalFolders
          ? ' to ${_assetPath(cwd, folderOf(name))}/'
          : '';
      stdOut.writeln(
        '$name: ${_size(bytes.length)} written$where, SHA-256 verified.',
      );
      ready.add(name);
    } on ModelFetchFailure catch (e) {
      stdErr.writeln('Error: $name: ${summarizeAttempts(e.attempts)}.');
      for (final attempt in e.attempts) {
        stdErr.writeln('  $attempt');
      }
      failed.add(name);
    } on FileSystemException catch (e) {
      stdErr.writeln('Error: $name: cannot write ${target.path}: ${e.message}');
      failed.add(name);
    }
  }

  if (options.auto) {
    _noteUnused(manifest, cwd, outDir, models, stdOut);
  }

  if (ready.isNotEmpty) {
    stdOut.writeln();
    // Every folder a ready file is in, in the order of first use.
    final used = <String>{for (final name in ready) folderOf(name)}.toList();
    if (outDir != null && !_isInside(cwd, outDir)) {
      stdOut.writeln(
        'Note: $outDir is outside the current folder; Flutter asset paths '
        'are relative to the app\'s root folder, so run this command there.',
      );
    } else if (options.pubspec) {
      for (final folder in used) {
        _ensurePubspecAsset(cwd, _assetPath(cwd, folder), stdOut, stdErr);
      }
    } else {
      stdOut
        ..writeln(
          used.length == 1
              ? 'Make sure pubspec.yaml lists the folder:'
              : 'Make sure pubspec.yaml lists the folders:',
        )
        ..writeln()
        ..writeln('flutter:')
        ..writeln('  assets:');
      for (final folder in used) {
        stdOut.writeln('    - ${_assetPath(cwd, folder)}/');
      }
    }
    final assetDir = outDir == null ? null : _assetPath(cwd, outDir);
    if (assetDir != null && assetDir != manifest.bundledDirectory) {
      stdOut
        ..writeln()
        ..writeln(
          'Load them with: '
          "${manifest.modelsClass}.bundled(directory: '$assetDir')",
        );
    }
  }
  if (failed.isNotEmpty) {
    stdErr.writeln(
      '\n${failed.length} of ${models.length} model file(s) failed: '
      '${failed.join(', ')}',
    );
    return cliExitFailure;
  }
  return cliExitOk;
}

Future<ModelUsageScan?> _scanApp(ModelManifest manifest, String cwd) async {
  final lib = Directory('$cwd${Platform.pathSeparator}lib');
  if (!await lib.exists()) return null;
  final sources = <String, String>{};
  await for (final entity in lib.list(recursive: true, followLinks: false)) {
    if (entity is! File || !entity.path.endsWith('.dart')) continue;
    final relative = entity.path
        .substring(cwd.length + 1)
        .replaceAll(r'\', '/');
    try {
      sources[relative] = await entity.readAsString();
    } on FileSystemException {
      // Unreadable files are skipped.
    }
  }
  return scanModelUsage(manifest, sources);
}

/// Names the files in the package's own folder (or the --out folder) that
/// the app does not need, so it can delete them.
///
/// Only that one folder is looked at, never another package's folder: an
/// app that also uses that package may need its files there. In an --out
/// folder, which another package's command may share, only the package's
/// own files are named.
void _noteUnused(
  ModelManifest manifest,
  String cwd,
  String? outDir,
  List<String> models,
  StringSink out,
) {
  final folder = outDir ?? _resolve(cwd, manifest.bundledDirectory);
  bool present(String name) =>
      File('$folder${Platform.pathSeparator}$name').existsSync();
  final extra = <String>[];
  final moved = <String>[];
  for (final file in manifest.files) {
    final own = file.package == manifest.package;
    if (outDir != null && !own) continue;
    if (!present(file.name)) continue;
    if (!models.contains(file.name)) {
      extra.add(file.name);
    } else if (outDir == null &&
        manifest.bundledDirectoryOf(file.name) != manifest.bundledDirectory &&
        File(
          '${_resolve(cwd, manifest.bundledDirectoryOf(file.name))}'
          '${Platform.pathSeparator}${file.name}',
        ).existsSync()) {
      // Needed, and also in its owner's folder, which the app loads it
      // from: this copy is a second one.
      moved.add(file.name);
    }
  }
  if (extra.isNotEmpty) {
    out
      ..writeln()
      ..writeln(
        'Also in $folder but not needed by your code (delete them to make '
        'the app smaller): ${extra.join(', ')}',
      );
  }
  if (moved.isNotEmpty) {
    final copies = [
      for (final name in moved)
        '$name (bundled from ${manifest.bundledDirectoryOf(name)}/)',
    ];
    out
      ..writeln()
      ..writeln(
        'Also in $folder, second copies of files your code loads from '
        'their owner\'s folder (delete them to make the app smaller): '
        '${copies.join(', ')}',
      );
  }
}

/// Adds `- <assetDir>/` under `flutter: assets:` in the app's pubspec.yaml
/// unless the folder is already listed.
void _ensurePubspecAsset(
  String cwd,
  String assetDir,
  StringSink out,
  StringSink err,
) {
  final file = File('$cwd${Platform.pathSeparator}pubspec.yaml');
  final entry = '$assetDir/';
  if (!file.existsSync()) {
    out
      ..writeln('No pubspec.yaml here; add this to your app\'s pubspec.yaml:')
      ..writeln()
      ..writeln('flutter:')
      ..writeln('  assets:')
      ..writeln('    - $entry');
    return;
  }
  final original = file.readAsStringSync();
  final edited = addPubspecAsset(original, entry);
  if (edited == null) {
    out.writeln('pubspec.yaml already lists $entry');
    return;
  }
  try {
    file.writeAsStringSync(edited);
    out.writeln('Added `- $entry` to flutter: assets: in pubspec.yaml.');
  } on FileSystemException catch (e) {
    err.writeln(
      'Warning: could not update pubspec.yaml (${e.message}); add '
      '`- $entry` under flutter: assets: yourself.',
    );
  }
}

/// [pubspec] with `- <entry>` added under `flutter:` `assets:`, or null when
/// the entry is already there. Keeps every other line as it is.
String? addPubspecAsset(String pubspec, String entry) {
  final newline = pubspec.contains('\r\n') ? '\r\n' : '\n';
  final lines = pubspec.split(RegExp(r'\r?\n'));
  final wanted = entry.replaceFirst(RegExp(r'/+$'), '');

  int indentOf(String line) => line.length - line.trimLeft().length;
  bool blankOrComment(String line) {
    final t = line.trim();
    return t.isEmpty || t.startsWith('#');
  }

  final flutterIndex = lines.indexWhere(
    (l) => RegExp(r'^flutter:\s*(#.*)?$').hasMatch(l),
  );
  if (flutterIndex < 0) {
    final body = [...lines];
    while (body.isNotEmpty && body.last.trim().isEmpty) {
      body.removeLast();
    }
    return [
      ...body,
      '',
      'flutter:',
      '  assets:',
      '    - $entry',
      '',
    ].join(newline);
  }
  // The flutter: block runs until the next top-level key.
  var blockEnd = lines.length;
  for (var i = flutterIndex + 1; i < lines.length; i++) {
    if (!blankOrComment(lines[i]) && indentOf(lines[i]) == 0) {
      blockEnd = i;
      break;
    }
  }
  var childIndent = 2;
  for (var i = flutterIndex + 1; i < blockEnd; i++) {
    if (!blankOrComment(lines[i])) {
      childIndent = indentOf(lines[i]);
      break;
    }
  }
  final assetsIndex = lines.indexWhere(
    (l) =>
        indentOf(l) == childIndent &&
        RegExp(r'^\s*assets:\s*(#.*)?$').hasMatch(l),
    flutterIndex + 1,
  );
  if (assetsIndex < 0 || assetsIndex >= blockEnd) {
    final pad = ' ' * childIndent;
    final insert = ['${pad}assets:', '$pad  - $entry'];
    return ([...lines]..insertAll(flutterIndex + 1, insert)).join(newline);
  }
  var lastItem = assetsIndex;
  int? itemIndent;
  for (var i = assetsIndex + 1; i < blockEnd; i++) {
    final line = lines[i];
    if (blankOrComment(line)) continue;
    final indent = indentOf(line);
    if (indent <= childIndent && !line.trimLeft().startsWith('-')) break;
    if (line.trimLeft().startsWith('-')) {
      itemIndent ??= indent;
      final value = line
          .trimLeft()
          .substring(1)
          .split(' #')
          .first
          .trim()
          .replaceAll(RegExp('^["\']|["\']\$'), '')
          .replaceFirst(RegExp(r'/+$'), '');
      // Flutter folder entries are not recursive, so only the folder
      // itself counts.
      if (value == wanted) return null;
      lastItem = i;
    } else if (indent > (itemIndent ?? childIndent)) {
      // A continuation of the previous item (flavors:, path: ...).
      lastItem = i;
    } else {
      break;
    }
  }
  final pad = ' ' * (itemIndent ?? childIndent + 2);
  return ([...lines]..insert(lastItem + 1, '$pad- $entry')).join(newline);
}

final Random _random = Random();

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

void _list(ModelManifest manifest, StringSink out) {
  final names = [for (final f in manifest.files) f.name];
  final width = names.fold<int>(0, (w, n) => max(w, n.length));
  out
    ..writeln('Model files of ${manifest.package}:')
    ..writeln();
  for (final file in manifest.files) {
    out.writeln(
      '${file.name.padRight(width)}  ${_size(file.sizeBytes).padLeft(8)}  '
      '${file.description}',
    );
    final hosts = file.nativeHosts.map((h) => h.label).join(', ');
    final owner = file.package == manifest.package
        ? ''
        : ', from ${file.package}';
    out.writeln('${''.padRight(width)}  sha256 ${file.sha256} ($hosts$owner)');
    if (manifest.bundledDirectories.length > 1) {
      out.writeln(
        '${''.padRight(width)}  bundled in '
        '${manifest.bundledDirectoryOf(file.name)}/',
      );
    }
  }
  out
    ..writeln()
    ..writeln(
      'Bundle what your code uses: dart run ${manifest.package}:download_models',
    )
    ..writeln(
      'Bundle some: dart run ${manifest.package}:download_models --models '
      '${names.take(2).join(',')}',
    );
}

String _size(int bytes) {
  if (bytes >= 1000000) return '${(bytes / 1000000).toStringAsFixed(1)} MB';
  if (bytes >= 1000) return '${(bytes / 1000).toStringAsFixed(1)} kB';
  return '$bytes B';
}

String _usage(ModelManifest manifest) {
  final p = manifest.package;
  final hosts = manifest.defaultHosts(web: false);
  return '''
Downloads the model files of $p into your app's assets, so the app bundles
them and works offline. Run it in your app's root folder.

Usage:
  dart run $p:download_models            (same as --auto)
  dart run $p:download_models --auto     the files your lib/ code uses
  dart run $p:download_models --models <file>[,<file>...]
  dart run $p:download_models --all
  dart run $p:download_models --list

Options:
  --auto            Scan lib/**/*.dart for $p API uses and bundle only the
                    files they need (prints what it chose and why).
  --models <files>  Comma-separated model files to bundle.
  --all             Bundle every model file.
  --list            List every model file with its size, SHA-256 and use.
  --out <dir>       ${_outHelp(manifest)}
  --host <url>      Download from this host (repeatable, tried in order;
                    replaces the defaults: ${hosts.join(' , ')}).
  --force           Download again even if a verified copy is present.
  --no-pubspec      Do not add the folder to pubspec.yaml.
  -h, --help        Show this help.

Files already present with the right SHA-256 are skipped and every download
is checked against its SHA-256. Each host gets 3 attempts (1 s, 2 s waits);
a 403 or 404 moves to the next host at once. Exit code: 0 on success, 1 when
a file failed or --auto found no use, 64 for invalid arguments.''';
}

String _outHelp(ModelManifest manifest) {
  final folders = manifest.bundledDirectories;
  if (folders.length == 1) {
    return 'Destination folder (default: ${manifest.bundledDirectory}).';
  }
  const pad = '                    ';
  final help = StringBuffer(
    'Put every file in this one folder. Default: each file\n'
    '${pad}in its own folder:',
  );
  for (final folder in folders) {
    final owners = <String>{
      for (final file in manifest.files)
        if (manifest.bundledDirectoryOf(file.name) == folder) file.package,
    };
    help.write('\n$pad  $folder/ (${owners.join(', ')} files)');
  }
  help.write(
    '\n${pad}Another package\'s folder is shared with that package, so\n'
    '${pad}an app that uses both bundles each file once.',
  );
  return help.toString();
}

String _trimSeparators(String path) {
  final trimmed = path.replaceFirst(RegExp(r'[\\/]+$'), '');
  return trimmed.isEmpty ? path : trimmed;
}

String _resolve(String cwd, String path) {
  final absolute =
      path.startsWith('/') ||
      path.startsWith(r'\') ||
      RegExp(r'^[A-Za-z]:[\\/]').hasMatch(path);
  final joined = absolute ? path : '$cwd${Platform.pathSeparator}$path';
  return joined.replaceFirst(RegExp(r'[\\/]+$'), '');
}

bool _isInside(String cwd, String path) =>
    path == cwd || path.startsWith('$cwd/') || path.startsWith('$cwd\\');

String _assetPath(String cwd, String outDir) {
  if (!_isInside(cwd, outDir)) return outDir.replaceAll(r'\', '/');
  final relative = outDir == cwd ? '' : outDir.substring(cwd.length + 1);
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
    required this.auto,
    required this.list,
    required this.help,
    required this.force,
    required this.pubspec,
    required this.hosts,
    this.out,
  });

  final List<String> models;
  final bool auto;
  final bool list;
  final bool help;
  final bool force;
  final bool pubspec;
  final List<String> hosts;
  final String? out;

  static _Options parse(List<String> arguments, ModelManifest manifest) {
    final requested = <String>[];
    final hosts = <String>[];
    var all = false;
    var auto = false;
    var list = false;
    var help = false;
    var force = false;
    var pubspec = true;
    var sawModels = false;
    String? out;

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
        case '--auto':
          auto = true;
        case '--list':
          list = true;
        case '--force':
          force = true;
        case '--no-pubspec':
          pubspec = false;
        case '--out':
          out = value();
          if (out.isEmpty) throw const _UsageError('--out needs a value.');
        case '--host':
          final host = value().trim();
          final uri = Uri.tryParse(host);
          if (uri == null || !(uri.isScheme('http') || uri.isScheme('https'))) {
            throw _UsageError('--host needs an http(s) URL, got "$host".');
          }
          hosts.add(host);
        case '-h' || '--help':
          help = true;
        default:
          throw _UsageError('Unknown argument "$argument".');
      }
    }

    if (help || list) {
      return _Options(
        models: const [],
        auto: false,
        list: list,
        help: help,
        force: force,
        pubspec: pubspec,
        hosts: hosts,
      );
    }
    final modes = [all, auto, sawModels].where((m) => m).length;
    if (modes > 1) {
      throw const _UsageError('Pass only one of --auto, --models and --all.');
    }
    if (sawModels && requested.isEmpty) {
      throw const _UsageError('--models needs at least one file name.');
    }
    final unknown = [
      for (final name in requested)
        if (manifest.file(name) == null) name,
    ];
    if (unknown.isNotEmpty) {
      throw _UsageError(
        'Not a model file of ${manifest.package}: ${unknown.join(', ')}. '
        'Known files: ${manifest.files.map((f) => f.name).join(', ')}.',
      );
    }
    final models = all
        ? [for (final f in manifest.files) f.name]
        : <String>{...requested}.toList(growable: false);
    return _Options(
      models: models,
      auto: !all && !sawModels,
      list: false,
      help: false,
      force: force,
      pubspec: pubspec,
      hosts: hosts,
      out: out,
    );
  }
}
