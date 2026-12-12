import 'package:flutter_test/flutter_test.dart';
import 'package:face_detection_tflite/src/model_loading/core/model_app_folder.dart';

/// Where the default model cache lives on each platform, with injected
/// platform values. Identical in every package; runs on the VM and in
/// Chrome.
void main() {
  ModelAppFolder resolve(
    String os, {
    Map<String, String> env = const {},
    String temp = '/tmp',
    String exe = '/opt/app/my_app',
    String? Function(String path)? readText,
  }) => resolveModelAppFolder(
    operatingSystem: os,
    environment: env,
    systemTemp: temp,
    executable: exe,
    readText: readText,
  );

  group('iOS', () {
    const sim =
        '/Users/me/Library/Developer/CoreSimulator/Devices/D1/data/'
        'Containers/Data/Application/1F2E-AB';
    test('<container>/Library/Application Support, from TMPDIR', () {
      // Platform.environment is empty on iOS: only systemTemp is known.
      final folder = resolve('ios', temp: '$sim/tmp');
      expect(folder.path, '$sim/Library/Application Support');
      expect(folder.note, isNull);
      expect(
        resolve('ios', temp: '$sim/tmp/').path,
        '$sim/Library/Application Support',
      );
    });

    test('a device container: /private/var is /var, as path_provider has', () {
      expect(
        resolve(
          'ios',
          temp: '/private/var/mobile/Containers/Data/Application/A-1/tmp',
        ).path,
        '/var/mobile/Containers/Data/Application/A-1/Library/Application Support',
      );
    });

    test(r'systemTemp is the container: it wins over $HOME', () {
      expect(
        resolve('ios', temp: '$sim/tmp', env: {'HOME': '/elsewhere'}).path,
        '$sim/Library/Application Support',
      );
    });

    test(r'no container in systemTemp: $HOME, without a trailing slash', () {
      for (final temp in ['/tmp', '/private/tmp', '/var/folders/x/T']) {
        expect(
          resolve('ios', temp: temp, env: {'HOME': '/h/'}).path,
          '/h/Library/Application Support',
          reason: temp,
        );
      }
    });

    test('neither: an exception naming cacheDirectory:', () {
      expect(
        () => resolve('ios', temp: '/var/folders/x/T'),
        throwsA(
          isA<ModelAppFolderException>().having(
            (e) => e.message,
            'message',
            allOf(contains(r'$HOME'), contains('cacheDirectory:')),
          ),
        ),
      );
    });
  });

  group('Android', () {
    test('/data/user/0/<package>/code_cache: the files folder', () {
      final folder = resolve(
        'android',
        temp: '/data/user/0/com.example.app/code_cache',
      );
      expect(folder.path, '/data/user/0/com.example.app/files');
      expect(folder.note, isNull);
    });

    test('a secondary user and a work profile', () {
      expect(
        resolve('android', temp: '/data/user/10/com.example.app/cache').path,
        '/data/user/10/com.example.app/files',
      );
    });

    test('/data/data/<package>/code_cache: the files folder', () {
      expect(
        resolve('android', temp: '/data/data/com.example.app/code_cache/').path,
        '/data/data/com.example.app/files',
      );
    });

    for (final temp in [
      '/storage/emulated/0/Android/data/com.example.app/cache',
      '/data/user/0/com.example.app',
      '/data/user/0/com.example.app/code_cache/deeper',
      '/data/user/x/com.example.app/code_cache',
      '/tmp',
    ]) {
      test('elsewhere ($temp): under the temporary folder, with a note', () {
        final trimmed = temp.endsWith('/')
            ? temp.substring(0, temp.length - 1)
            : temp;
        final folder = resolve('android', temp: temp);
        expect(folder.path, '$trimmed/model_cache');
        expect(
          folder.note,
          allOf(contains(trimmed), contains('cacheDirectory:')),
        );
        expect(folder.toString(), contains(folder.note!));
      });
    }
  });

  group('macOS', () {
    const exe = '/Applications/My App.app/Contents/MacOS/my_app';
    const plist = '''
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0">
<dict>
	<key>CFBundleExecutable</key>
	<string>my_app</string>
	<key>CFBundleIdentifier</key>
	<string>com.example.myApp</string>
</dict>
</plist>
''';

    test('the bundle id from Contents/Info.plist', () {
      final read = <String>[];
      final folder = resolve(
        'macos',
        env: {'HOME': '/Users/me'},
        exe: exe,
        readText: (path) {
          read.add(path);
          return plist;
        },
      );
      expect(read, ['/Applications/My App.app/Contents/Info.plist']);
      expect(
        folder.path,
        '/Users/me/Library/Application Support/com.example.myApp',
      );
      expect(folder.note, isNull);
    });

    test('no Info.plist, an unreadable one or no id: the executable name', () {
      for (final reader in <String? Function(String)>[
        (_) => null,
        (_) => throw const FormatException('binary plist'),
        (_) => '<plist><dict></dict></plist>',
        (_) => '<key>CFBundleIdentifier</key><string>\$(ID)</string>',
      ]) {
        expect(
          resolve(
            'macos',
            env: {'HOME': '/Users/me'},
            exe: exe,
            readText: reader,
          ).path,
          '/Users/me/Library/Application Support/my_app',
        );
      }
    });

    test('not inside an app bundle: the executable name', () {
      expect(
        resolve(
          'macos',
          env: {'HOME': '/Users/me'},
          exe: '/usr/local/bin/dart',
          readText: (_) => fail('no bundle to read'),
        ).path,
        '/Users/me/Library/Application Support/dart',
      );
    });

    test('no HOME: an exception', () {
      expect(
        () => resolve('macos', exe: exe),
        throwsA(isA<ModelAppFolderException>()),
      );
    });
  });

  group('Windows', () {
    test(r'%LOCALAPPDATA%\<executable name>, .exe dropped', () {
      final folder = resolve(
        'windows',
        env: {'LOCALAPPDATA': r'C:\Users\me\AppData\Local'},
        exe: r'C:\Program Files\My App\my_app.EXE',
      );
      expect(folder.path, r'C:\Users\me\AppData\Local\my_app');
      expect(folder.note, isNull);
    });

    test('no LOCALAPPDATA: an exception naming cacheDirectory:', () {
      expect(
        () => resolve('windows', exe: r'C:\a\b.exe'),
        throwsA(
          isA<ModelAppFolderException>().having(
            (e) => e.message,
            'message',
            allOf(contains('LOCALAPPDATA'), contains('cacheDirectory:')),
          ),
        ),
      );
    });
  });

  group('Linux', () {
    test(r'$XDG_DATA_HOME/<executable name>', () {
      expect(
        resolve(
          'linux',
          env: {'XDG_DATA_HOME': '/data/me/', 'HOME': '/home/me'},
          exe: '/opt/my_app/bundle/my_app',
        ).path,
        '/data/me/my_app',
      );
    });

    test(r'no XDG_DATA_HOME, or a relative one: $HOME/.local/share', () {
      for (final env in [
        {'HOME': '/home/me'},
        {'HOME': '/home/me', 'XDG_DATA_HOME': 'relative/dir'},
        {'HOME': '/home/me', 'XDG_DATA_HOME': ''},
      ]) {
        expect(
          resolve('linux', env: env, exe: '/opt/b/my_app').path,
          '/home/me/.local/share/my_app',
        );
      }
    });

    test('neither: an exception', () {
      expect(() => resolve('linux'), throwsA(isA<ModelAppFolderException>()));
    });
  });

  test('another OS: under the temporary folder, with a note', () {
    final folder = resolve('fuchsia', temp: '/tmp/');
    expect(folder.path, '/tmp/model_cache');
    expect(folder.note, contains('fuchsia'));
  });
}
