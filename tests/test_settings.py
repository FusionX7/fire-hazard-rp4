"""Mistakes in the files must be reported clearly, and the bot token must never be shown."""

from pathlib import Path

import pytest

from fire_hazard_cnn import settings as module
from fire_hazard_cnn.settings import PROJECT_DIR, Pin, Pins, SettingsError, load_pins, load_secrets, load_settings

TOKEN = "123456789:" + "FAKE-token_for_tests" * 2

GOOD = """
[camera]
name = "Kitchen"
source = "0"
[detector]
model = "models/best.tflite"
fire_confidence = 0.25
smoke_confidence = 0.4
frames_per_second = 4
[paths]
data_dir = "saved"
live_dir = "/tmp/live"
"""


@pytest.fixture
def settings_file(tmp_path):
    def write(text):
        path = tmp_path / "settings.toml"
        path.write_text(text)
        return path
    return write


@pytest.fixture
def secrets_file(tmp_path):
    def write(token=f'"{TOKEN}"', ids="[111, 222]", extra="", mode=0o600):
        path = tmp_path / "secrets.toml"
        path.write_text(f"[telegram]\nbot_token = {token}\nallowed_user_ids = {ids}\n{extra}")
        path.chmod(mode)
        return path
    return write


# settings.toml ---------------------------------------------------------------

def test_every_setting_loads(settings_file):
    path = settings_file(GOOD)
    s = load_settings(path)

    assert (s.camera_name, s.fire_confidence, s.smoke_confidence) == ("Kitchen", 0.25, 0.4)
    assert (s.camera_source, s.frames_per_second) == ("0", 4.0)
    assert s.model_path == path.parent / "models/best.tflite"  # from the file's folder, wherever you run it
    assert s.data_dir == path.parent / "saved"
    assert s.live_dir == Path("/tmp/live")
    assert s.shared_files().state_path == Path("/tmp/live/state.json")
    assert s.shared_files().alarms_dir == path.parent / "saved/alarms"


@pytest.mark.parametrize("on_pi", [True, False])
def test_live_folder_is_in_memory_on_the_pi(settings_file, monkeypatch, tmp_path, on_pi):
    memory = tmp_path / "shm"
    if on_pi:
        memory.mkdir()
    monkeypatch.setattr(module, "MEMORY_DIR", memory)
    path = settings_file(GOOD.replace('live_dir = "/tmp/live"', ""))

    expected = memory / "fire-hazard" if on_pi else path.parent / "runs/detector/live"
    assert load_settings(path).live_dir == expected


@pytest.mark.parametrize("old, new, mentions", [
    ("fire_confidence = 0.25", "fire_confidence = 25", "fire_confidence"),
    ("fire_confidence = 0.25", 'fire_confidence = "0.25"', "fire_confidence"),
    ("fire_confidence = 0.25", "fire_confidence = true", "fire_confidence"),
    ("fire_confidence = 0.25", "fire_confidence = nan", "fire_confidence"),
    ("fire_confidence = 0.25", "", "fire_confidence in [detector] is missing"),
    ("frames_per_second = 4", "frames_per_second = 0", "frames_per_second"),
    ("frames_per_second = 4", "frames_per_second = 200", "frames_per_second"),
    ("frames_per_second = 4", "frames_per_second = true", "frames_per_second"),
    ('source = "0"', "source = 0", "source"),
    ('name = "Kitchen"', 'name = " "', "name"),
    ('data_dir = "saved"', 'data_dir = ""', "data_dir"),
    ('live_dir = "/tmp/live"', 'livedir = "/tmp/live"', "livedir"),
    ("[camera]", "[camra]", "camra"),
    ("[camera]", "[camera", "line 2"),
    ("[camera]", '[telegram]\nbot_token = "x"\n[camera]', "telegram doesn't belong"),
])
def test_mistakes_say_what_to_fix(settings_file, old, new, mentions):
    assert old in GOOD
    with pytest.raises(SettingsError) as e:
        load_settings(settings_file(GOOD.replace(old, new)))
    assert mentions in str(e.value)


def test_missing_section_and_missing_file(settings_file, tmp_path):
    with pytest.raises(SettingsError, match=r"\[camera\] is missing"):
        load_settings(settings_file(GOOD.replace('[camera]\nname = "Kitchen"\nsource = "0"', "")))
    with pytest.raises(SettingsError, match="doesn't exist"):
        load_settings(tmp_path / "nothing.toml")


def test_the_real_settings_file_is_valid():
    s = load_settings()
    assert s.model_path.suffix == ".tflite"


# secrets.toml ----------------------------------------------------------------

def test_secrets_load(secrets_file, caplog):
    s = load_secrets(secrets_file())
    assert (s.bot_token, s.allowed_user_ids) == (TOKEN, (111, 222))
    assert caplog.text == ""


def test_printing_secrets_hides_the_token(secrets_file):
    s = load_secrets(secrets_file())
    assert TOKEN not in f"{s} {s!r}"


@pytest.mark.parametrize("bad", [
    {"token": '""'},
    {"token": f'"{TOKEN[:20]}"'},
    {"token": f'"{TOKEN} "'},
    {"token": TOKEN},                       # quotes forgotten
    {"ids": "[]"},                          # nobody would get the alarm
    {"ids": '["111"]'},
    {"ids": "[true]"},
    {"ids": "[-100123]"},                   # a group, where anyone could press the buttons
    {"ids": "111"},
    {"ids": "[111, 123456789]"},            # the bot's own ID, which is the start of the token
    {"extra": f'bot_tokn = "{TOKEN}"'},
])
def test_wrong_secrets_are_refused_without_showing_the_token(secrets_file, bad):
    with pytest.raises(SettingsError) as e:
        load_secrets(secrets_file(**bad))
    assert TOKEN[:20] not in str(e.value)
    assert e.value.__cause__ is None and e.value.__suppress_context__ or e.value.__context__ is None


def test_missing_secrets_file_says_how_to_make_it(tmp_path):
    with pytest.raises(SettingsError, match="Copy secrets.example.toml"):
        load_secrets(tmp_path / "secrets.toml")


def test_warns_when_others_can_read_the_secrets(secrets_file, caplog):
    assert load_secrets(secrets_file(mode=0o644)).bot_token == TOKEN
    assert "chmod 600" in caplog.text
    assert TOKEN not in caplog.text


def test_check_command_never_prints_the_token(secrets_file, monkeypatch, capsys):
    path = secrets_file()
    monkeypatch.setattr(module.load_secrets, "__defaults__", (path,))
    with pytest.raises(SystemExit) as e:
        module.main()
    out = capsys.readouterr()
    assert e.value.code == 0
    assert "secrets.toml   OK" in out.out
    assert TOKEN[:20] not in out.out + out.err


# .env ------------------------------------------------------------------------

@pytest.fixture
def pins(tmp_path):
    def load(text="", **environ):
        (tmp_path / ".env").write_text(text)
        return load_pins(tmp_path / ".env", environ)
    return load


def test_pins_load(pins):
    assert pins("""
# a comment
SIREN_GPIO_PIN=17          # position 11
export WATER_GPIO_PIN = "5"
WATER_GPIO_ACTIVE='LOW'
SOMETHING_ELSE=left alone
""") == Pins(siren=Pin(17, active_high=True), water=Pin(5, active_high=False))


def test_without_pins_nothing_is_connected(pins, tmp_path):
    nothing = Pins(siren=None, water=None)
    assert load_pins(tmp_path / "not there", {}) == nothing
    assert pins("SIREN_GPIO_PIN=\nWATER_GPIO_PIN=") == nothing
    assert load_pins(PROJECT_DIR / ".env.example", {}) == nothing


def test_the_environment_wins(pins):
    assert pins("SIREN_GPIO_PIN=17", SIREN_GPIO_PIN="22").siren.number == 22
    assert pins("SIREN_GPIO_PIN=17", SIREN_GPIO_PIN="").siren is None


@pytest.mark.parametrize("active, allowed", [
    ("high", {9, 10, 11, 12, 13, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27}),
    ("low", {2, 3, 4, 5, 6, 7, 8}),
])
def test_only_pins_that_are_off_while_the_pi_starts(pins, active, allowed):
    """Any other pin would open the water at every start, before a program can stop it."""
    accepted = set()
    for number in range(-1, 60):
        try:
            assert pins(f"WATER_GPIO_PIN={number}\nWATER_GPIO_ACTIVE={active}").water.number == number
            accepted.add(number)
        except SettingsError as e:
            assert "while the Pi starts" in str(e)
    assert accepted == allowed


@pytest.mark.parametrize("text, mentions", [
    ("SIREN_GPIO_PIN=seventeen", "'seventeen'"),
    ("SIREN_GPIO_PIN=17.0", "SIREN_GPIO_PIN"),
    ("SIREN_GPIO_PIN=\u00b2", "SIREN_GPIO_PIN"),  # a small 2, which Python also calls a digit
    ("SIREN_GPIO_PIN=17\nSIREN_GPIO_ACTIVE=yes", "must be high or low"),
    ("SIREN_PIN=17", "SIREN_PIN is not a setting"),
    ("SIREN_GPIO_PIN 17", "line 1"),
    ("SIREN_GPIO_PIN=17\nWATER_GPIO_PIN=17", "both on GPIO 17"),
])
def test_mistakes_in_env_are_explained(pins, text, mentions):
    with pytest.raises(SettingsError) as e:
        pins(text)
    assert mentions in str(e.value)


# git -------------------------------------------------------------------------

def test_git_ignores_the_pins_of_this_computer():
    assert ".env" in (PROJECT_DIR / ".gitignore").read_text().splitlines()


def test_git_ignores_the_secrets_and_the_example_is_empty():
    assert "secrets.toml" in (PROJECT_DIR / ".gitignore").read_text().splitlines()
    with pytest.raises(SettingsError, match="bot_token"):
        load_secrets(PROJECT_DIR / "secrets.example.toml")
