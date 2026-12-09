/// Overall progress of a model download.
library;

/// Progress of a download of one or more model files.
///
/// Totals come from the package's built-in size table, so they are known
/// before the first byte arrives and never null.
class ModelDownloadProgress {
  /// Creates a progress report.
  const ModelDownloadProgress({
    required this.file,
    required this.fileIndex,
    required this.fileCount,
    required this.fileBytes,
    required this.fileTotal,
    required this.bytes,
    required this.totalBytes,
  });

  /// The file being downloaded (the last one once everything is done; empty
  /// when nothing had to be downloaded).
  final String file;

  /// Zero-based position of [file] among the files being downloaded.
  final int fileIndex;

  /// How many files this download fetches (files already available are not
  /// counted).
  final int fileCount;

  /// Bytes of [file] received so far.
  final int fileBytes;

  /// Expected size of [file] in bytes.
  final int fileTotal;

  /// Bytes received so far over all files.
  final int bytes;

  /// Expected size of all files in bytes.
  final int totalBytes;

  /// Overall progress from 0.0 to 1.0. It is 1.0 once every file is done,
  /// and also when nothing had to be downloaded.
  double get fraction {
    if (totalBytes <= 0) return 1.0;
    final value = bytes / totalBytes;
    return value < 0 ? 0.0 : (value > 1 ? 1.0 : value);
  }

  @override
  String toString() =>
      'ModelDownloadProgress($file ${fileIndex + 1}/$fileCount, '
      '$bytes/$totalBytes bytes, ${(fraction * 100).toStringAsFixed(1)}%)';
}

/// Receives download progress.
typedef ModelDownloadProgressCallback =
    void Function(ModelDownloadProgress progress);
