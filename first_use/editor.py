"""Verify a YDK round trip with a compatible local EDOPro 41.0.2 Linux portable build."""
import json
import os
import shutil
import subprocess
import time

from edopro_x11 import EditorWindow
from validate import digest, read_ydk


def find_window():
    output = subprocess.check_output(['xwininfo', '-root', '-tree'], text=True, timeout=3)
    return {line.split()[0] for line in output.splitlines()
            if 'EDOPro' in line and line.strip().startswith('0x')}


def setup(app, portable, paths, source):
    # The client sets its working directory to the resolved executable directory.
    shutil.copy2(portable/'EDOPro', app/'EDOPro')
    for name in ('libocgcore.so', 'fonts', 'script', 'skin', 'sound', 'textures'):
        (app/name).symlink_to(portable/name)
    for name in ('config', 'deck', 'expansions', 'lflists', 'pics', 'puzzles', 'repositories', 'replay', 'screenshots'):
        (app/name).mkdir()
    for name in ('strings.conf', 'languages'):
        (app/'config'/name).symlink_to(portable/'config'/name)
    (app/'config/configs.json').write_text(json.dumps({'repos': [], 'servers': [], 'urls': []}))
    (app/'config/system.conf').write_text('driver_type = software\nvsync = 0\nenable_sound = 0\nenable_music = 0\nshowFPS = 0\n')
    (app/'cards.cdb').symlink_to(paths['base'])
    shutil.copy2(paths['delta'], app/'expansions/cards.delta.cdb')
    shutil.copy2(paths['rules'], app/'lflists/0TCG.lflist.conf')
    shutil.copy2(source, app/'deck/000ydkgen.ydk')


def verify(work, portable, paths, source, expected, checker):
    if not os.environ.get('DISPLAY'):
        raise ValueError('--editor requires an X11 display (DISPLAY)')
    app = work/'editor'
    app.mkdir()
    setup(app, portable, paths, source)
    before = find_window()
    child = subprocess.Popen([
        'bwrap', '--unshare-net', '--unshare-pid', '--die-with-parent', '--ro-bind', '/', '/',
        '--dev', '/dev', '--proc', '/proc', '--bind', str(app), str(app), '--chdir', str(app),
        '--clearenv', '--setenv', 'HOME', str(app), '--setenv', 'XDG_CONFIG_HOME', str(app/'config'),
        '--setenv', 'LD_LIBRARY_PATH', str(portable), '--setenv', 'LIBGL_ALWAYS_SOFTWARE', '1',
        '--setenv', 'GALLIUM_DRIVER', 'llvmpipe', '--setenv', 'LP_NUM_THREADS', '2',
        '--setenv', 'DISPLAY', os.environ['DISPLAY'], '--setenv', 'PATH', '/usr/bin:/bin',
        '--', './EDOPro'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    window = None
    error = None
    try:
        for _ in range(45):
            wins = find_window() - before
            if len(wins) == 1:
                break
            if child.poll() is not None:
                raise RuntimeError('isolated editor exited before opening')
            time.sleep(.2)
        else:
            raise RuntimeError('no unique new editor window')
        window = EditorWindow(next(iter(wins)))
        time.sleep(2.3)
        # Direct input only to the isolated window, using the tested default layout.
        window.click(561, 368)
        window.click(508, 384)
        time.sleep(.6)
        window.click(517, 25)
        window.click(450, 50)
        time.sleep(.25)
        window.click(452, 85)
        for key in 'ydkgenroundtrip':
            window.key(key)
        window.click(566, 85)
        saved = app/'deck/ydkgenroundtrip.ydk'
        for _ in range(10):
            if saved.is_file():
                break
            time.sleep(.2)
        if not saved.is_file():
            raise RuntimeError('Deck Editor Save As did not produce the expected scratch file')
        sections = read_ydk(saved)
        if sections != expected:
            raise ValueError('editor dropped, reordered, moved or added entries')
        errors = checker(sections)
        if errors:
            raise ValueError(f'editor saved illegal deck: {sorted(errors)}')
        saved_hash = digest(saved)
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
        error = exc
    finally:
        if window is not None:
            window.close()
        if child.poll() is None:
            child.terminate()
        try:
            log = child.communicate(timeout=5)[0]
        except subprocess.TimeoutExpired:
            child.kill()
            log = child.communicate(timeout=3)[0]
    if error is not None:
        tail = '\n'.join(log.splitlines()[-8:])
        raise RuntimeError(f'{error}\nEditor diagnostic (local):\n{tail}' if tail else str(error)) from error
    if not any(line.strip() == 'EDOPro version 41.0.2' for line in log.splitlines()):
        raise RuntimeError('could not confirm EDOPro 41.0.2; use the verified Linux portable build')
    print('EDOPro 41.0.2 Save As: same cards and order in each section; independent readback PASS', flush=True)
    return saved_hash
