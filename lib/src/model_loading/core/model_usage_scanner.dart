/// Finds the model files an app needs by scanning its Dart source for a
/// package's API uses (`download_models --auto`).
///
/// A token scan, not a parser: no `analyzer` dependency, so it never
/// conflicts with the app's own dependencies. It is conservative: when it
/// cannot tell which value a parameter has, it takes every file that value
/// could need, and says so.
library;

import 'model_manifest.dart';

/// The outcome of [scanModelUsage].
class ModelUsageScan {
  /// Creates a scan result.
  const ModelUsageScan({
    required this.used,
    required this.files,
    required this.reasons,
  });

  /// Whether any trigger (the package's detector class) appears.
  final bool used;

  /// The files the scanned code needs, in manifest order.
  final List<String> files;

  /// One line per decision, such as
  /// `lib/main.dart:12: AnimalDetector(poseModel: AnimalPoseModel.hrnet) -> superanimal_hrnet_w32_float16.tflite`.
  final List<String> reasons;
}

/// Scans [sources] (path to Dart source) for the uses in [manifest]'s usage
/// map.
ModelUsageScan scanModelUsage(
  ModelManifest manifest,
  Map<String, String> sources,
) {
  final usage = manifest.usage;
  final needed = <String>{};
  final reasons = <String>[];
  var used = false;
  var calls = 0;

  final paths = sources.keys.toList()..sort();
  final stripped = {
    for (final path in paths) path: stripCommentsAndStrings(sources[path]!),
  };
  // The option arguments of trigger calls, already decided by _applyCall:
  // `tokens` must not count them again (`AnimalDetector(enablePose: false,
  // poseModel: AnimalPoseModel.hrnet)` needs no HRNet).
  final consumed = <String, List<(int, int)>>{};

  void need(Iterable<String> files, String why) {
    final list = files.toList();
    needed.addAll(list);
    reasons.add('$why -> ${list.isEmpty ? 'no extra file' : list.join(', ')}');
  }

  for (final path in paths) {
    final code = stripped[path]!;
    for (final trigger in usage.triggers) {
      final pattern = RegExp(
        '(?<![A-Za-z0-9_\$])${RegExp.escape(trigger)}(?![A-Za-z0-9_\$])'
        r'(\s*\.\s*[A-Za-z_$][A-Za-z0-9_$]*)?\s*(\()?',
      );
      for (final match in pattern.allMatches(code)) {
        used = true;
        if (match.group(2) == null) continue;
        final open = match.end - 1;
        final close = _matchingParen(code, open);
        if (close < 0) continue;
        calls++;
        final call = code
            .substring(match.start, open)
            .replaceAll(RegExp(r'\s+'), '');
        final where = '$path:${_line(code, match.start)}';
        final args = _namedArguments(code.substring(open + 1, close));
        for (final option in usage.options) {
          final arg = args[option.parameter];
          if (arg == null) continue;
          (consumed[path] ??= []).add((
            open + 1 + arg.start,
            open + 1 + arg.end,
          ));
        }
        _applyCall(
          usage,
          {for (final MapEntry(:key, :value) in args.entries) key: value.value},
          '$where: $call(...)',
          need,
        );
      }
    }
  }

  if (!used) {
    return ModelUsageScan(used: false, files: const [], reasons: reasons);
  }

  need(usage.baseFiles, 'always needed by ${usage.triggers.join(' / ')}');
  if (calls == 0) {
    _applyCall(
      usage,
      const {},
      '${usage.triggers.join(' / ')} is mentioned but never called; '
      'assuming the defaults',
      need,
    );
  }

  for (final path in paths) {
    final code = stripped[path]!;
    for (final MapEntry(key: token, value: files) in usage.tokens.entries) {
      final parts = token.split('.');
      final pattern = RegExp(
        '(?<![A-Za-z0-9_\$])'
        '${parts.map(RegExp.escape).join(r'\s*\.\s*')}'
        r'(?![A-Za-z0-9_$])',
      );
      final spans = consumed[path] ?? const <(int, int)>[];
      final match = pattern
          .allMatches(code)
          .where(
            (m) => !spans.any((span) => m.start >= span.$1 && m.end <= span.$2),
          )
          .firstOrNull;
      if (match != null) {
        need(files, '$path:${_line(code, match.start)}: uses $token');
      }
    }
  }

  return ModelUsageScan(
    used: true,
    files: [
      for (final file in manifest.files)
        if (needed.contains(file.name)) file.name,
    ],
    reasons: reasons,
  );
}

void _applyCall(
  ModelUsage usage,
  Map<String, String> args,
  String where,
  void Function(Iterable<String> files, String why) need,
) {
  // The possible values of every option in this call.
  final possible = <String, Set<String>>{};
  final notes = <String>[];
  for (final option in usage.options) {
    final raw = args[option.parameter];
    if (raw == null) {
      possible[option.parameter] = {option.defaultValue};
      continue;
    }
    final value = _constantValue(option, raw);
    if (value != null) {
      possible[option.parameter] = {value};
      notes.add('${option.parameter}: $value');
    } else {
      possible[option.parameter] = option.values.keys.toSet();
      notes.add(
        '${option.parameter}: `$raw` is not a constant, so every value '
        '(${option.values.keys.join(', ')})',
      );
    }
  }
  for (final option in usage.options) {
    final gate = option.enabledBy;
    if (gate != null && !(possible[gate]?.contains('true') ?? true)) continue;
    final files = <String>{
      for (final value in possible[option.parameter]!) ...?option.values[value],
    };
    final detail = notes.isEmpty ? 'defaults' : notes.join('; ');
    need(files, '$where [$detail] ${option.parameter}');
  }
  if (usage.options.isEmpty) need(const [], where);
}

String? _constantValue(ModelOption option, String raw) {
  final value = raw.trim();
  final enumType = option.enumType;
  if (enumType == null) {
    if (value == 'true' || value == 'false') return value;
    return null;
  }
  final qualified = RegExp(
    '^${RegExp.escape(enumType)}'
    r'\s*\.\s*([A-Za-z_$][A-Za-z0-9_$]*)$',
  ).firstMatch(value);
  final shorthand = RegExp(
    r'^\.\s*([A-Za-z_$][A-Za-z0-9_$]*)$',
  ).firstMatch(value);
  final name = (qualified ?? shorthand)?.group(1);
  if (name != null && option.values.containsKey(name)) return name;
  return null;
}

/// The named arguments `name: value` at the top level of an argument list.
///
/// Each value comes with its span (start and end offsets) in [args].
Map<String, ({String value, int start, int end})> _namedArguments(String args) {
  final result = <String, ({String value, int start, int end})>{};
  var depth = 0;
  var start = 0;
  void take(int end) {
    final part = args.substring(start, end);
    final match = RegExp(
      r'^\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*:(?!:)([\s\S]*)$',
    ).firstMatch(part);
    if (match == null) return;
    final raw = match.group(2)!;
    final valueStart = start + part.length - raw.length;
    result[match.group(1)!] = (value: raw.trim(), start: valueStart, end: end);
  }

  for (var i = 0; i < args.length; i++) {
    final c = args[i];
    if (c == '(' || c == '[' || c == '{') depth++;
    if (c == ')' || c == ']' || c == '}') depth--;
    if (c == ',' && depth == 0) {
      take(i);
      start = i + 1;
    }
  }
  take(args.length);
  return result;
}

int _matchingParen(String code, int open) {
  var depth = 0;
  for (var i = open; i < code.length; i++) {
    final c = code[i];
    if (c == '(') depth++;
    if (c == ')') {
      depth--;
      if (depth == 0) return i;
    }
  }
  return -1;
}

int _line(String code, int offset) =>
    '\n'.allMatches(code.substring(0, offset)).length + 1;

/// [source] with comments and string literal contents replaced by spaces,
/// keeping every line break so line numbers stay right.
///
/// Interpolated expressions inside strings are blanked too: a model choice
/// hidden in a string interpolation is not seen.
String stripCommentsAndStrings(String source) {
  final out = StringBuffer();
  var i = 0;
  final n = source.length;
  void blank(int from, int to) {
    for (var k = from; k < to; k++) {
      out.write(source[k] == '\n' ? '\n' : ' ');
    }
  }

  while (i < n) {
    final c = source[i];
    final next = i + 1 < n ? source[i + 1] : '';
    if (c == '/' && next == '/') {
      final end = source.indexOf('\n', i);
      final stop = end < 0 ? n : end;
      blank(i, stop);
      i = stop;
      continue;
    }
    if (c == '/' && next == '*') {
      var depth = 1;
      var k = i + 2;
      while (k < n && depth > 0) {
        if (source.startsWith('/*', k)) {
          depth++;
          k += 2;
        } else if (source.startsWith('*/', k)) {
          depth--;
          k += 2;
        } else {
          k++;
        }
      }
      blank(i, k);
      i = k;
      continue;
    }
    if (c == '"' || c == "'") {
      final raw = i > 0 && source[i - 1] == 'r';
      final triple = source.startsWith(c * 3, i);
      final quote = triple ? c * 3 : c;
      var k = i + quote.length;
      while (k < n) {
        if (!raw && source[k] == '\\') {
          k += 2;
          continue;
        }
        if (source.startsWith(quote, k)) {
          k += quote.length;
          break;
        }
        if (!triple && source[k] == '\n') break;
        k++;
      }
      if (k > n) k = n;
      out.write(quote);
      blank(i + quote.length, k);
      i = k;
      continue;
    }
    out.write(c);
    i++;
  }
  return out.toString();
}
