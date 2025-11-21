import threading
import numpy as np
import sounddevice as sd
from pynput import keyboard

# ===== 設定 =====
SAMPLE_RATE = 44100 * 2
DURATION = 1          # 0.1 秒
VOLUME = 0.1
BLOCK_SIZE = 256       # 小さめのブロックで低レイテンシを狙う

# ★ ここで周波数レンジを変更できます ★
MIN_FREQ = 100.0        # 最低周波数（Hz）
MAX_FREQ = 1000.0       # 最高周波数（Hz）

# ★ 再生中にどれだけ周波数を下げるか（Hz）★
FREQ_DECREASE = 30.0

# ★ ここにヘッドフォンのデバイス番号を入れる（例：4）★
DEVICE_INDEX = None     # 例: 4 にするとデバイス番号 4 を使用

# ===== 再生用の共有バッファ =====
current_wave = np.zeros(0, dtype=np.float32)
play_pos = 0
wave_lock = threading.Lock()


def key_to_frequency(key) -> float:
    """
    キー入力から MIN_FREQ〜MAX_FREQ の周波数を決める。
    実行ごとに結果が変わらないよう、hash() は使用しない。
    """
    # 1. 通常の文字キー
    if hasattr(key, 'char') and key.char is not None:
        code = ord(key.char)
    # 2. 特殊キー (Enter, Shift, 矢印キー など)
    elif hasattr(key, 'vk') and key.vk is not None:
        code = key.vk
    else:
        # 3. それ以外は、文字列表現から決定的なコードを作る
        s = str(key)
        code = sum(ord(c) for c in s) & 0xFF  # 0〜255 に収める

    # MIN_FREQ〜MAX_FREQ の範囲に正規化
    low = float(MIN_FREQ)
    high = float(MAX_FREQ)
    if high < low:
        low, high = high, low  # 入れ替え

    span = high - low
    if span <= 0:
        return low

    ratio = (code % 256) / 255.0
    freq = low + span * ratio
    return float(freq)


def generate_square_wave_glide(freq_start: float,
                               duration: float,
                               sample_rate: int = SAMPLE_RATE,
                               freq_decrease: float = FREQ_DECREASE):
    """
    再生中に周波数がなめらかに減少し、かつ音量も時間とともに減衰する矩形波を生成。
    """
    N = int(sample_rate * duration)
    if N <= 0:
        return np.zeros(0, dtype=np.float32)

    # 終了周波数（MIN_FREQ 未満にはしない）
    freq_end = max(freq_start - freq_decrease, MIN_FREQ)

    # サンプルごとの瞬時周波数を線形補間
    inst_freq = np.linspace(freq_start, freq_end, N, endpoint=False)

    # 周波数から位相への積分（累積和）
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / sample_rate

    # 矩形波
    wave = np.sign(np.sin(phase))

    # ★ 音量減衰エンベロープ（0〜duration で 1 → 0 に線形減衰）★
    envelope = np.linspace(1.0, 0.0, N, endpoint=False)

    # ボリュームとエンベロープを掛ける
    wave = (VOLUME * wave * envelope).astype(np.float32)
    return wave  # shape: (N,)


def audio_callback(outdata, frames, time, status):
    """
    sounddevice のストリームから呼ばれるコールバック。
    current_wave から必要なサンプルだけ outdata に書き込む。
    """
    global current_wave, play_pos

    if status:
        print("Audio status:", status)

    mono = np.zeros(frames, dtype=np.float32)

    with wave_lock:
        if play_pos < len(current_wave):
            remain = len(current_wave) - play_pos
            n = min(frames, remain)
            mono[:n] = current_wave[play_pos:play_pos + n]
            play_pos += n

    stereo = np.column_stack([mono, mono])
    outdata[:] = stereo


def on_press(key):
    """
    キーが押されたときのコールバック。
    current_wave を新しい「ポン」に差し替えるだけなので高速。
    """
    global current_wave, play_pos

    # Shift 系キーは音を鳴らさない
    if key in (keyboard.Key.shift,
               keyboard.Key.shift_l,
               keyboard.Key.shift_r):
        return

    freq = key_to_frequency(key)

    wave = generate_square_wave_glide(freq, DURATION)

    with wave_lock:
        current_wave = wave
        play_pos = 0


def on_release(key):
    """
    キーが離されたとき。ESC で終了。
    """
    if key == keyboard.Key.esc:
        print("ESC が押されたので終了します。")
        return False


def main():
    print("キーボード Pong (ヘッドフォン対応版) 起動中…")
    print(f"現在の周波数レンジ: {MIN_FREQ}Hz 〜 {MAX_FREQ}Hz")
    print(f"再生中の周波数減少量: {FREQ_DECREASE}Hz")
    print("どのキーを押しても、その周波数からなめらかに周波数が下がり、音量も減衰する 0.1秒ポンが鳴ります。")
    print("Shift キーは音が鳴りません。")
    if DEVICE_INDEX is None:
        print("出力デバイス: OS の既定デバイス（ヘッドフォンを既定にするとそこで鳴ります）")
    else:
        print(f"出力デバイス: index {DEVICE_INDEX}")

    sd.default.samplerate = SAMPLE_RATE
    sd.default.channels = 2  # ステレオ

    with sd.OutputStream(
        samplerate=SAMPLE_RATE,
        channels=2,
        dtype='float32',
        callback=audio_callback,
        blocksize=BLOCK_SIZE,
        latency='low',
        device=DEVICE_INDEX,
    ):
        with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
            listener.join()


if __name__ == "__main__":
    main()
