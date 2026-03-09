import numpy as np
import pywt
from matplotlib import pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from scipy.signal import medfilt, iirnotch, filtfilt, butter


# 修改ECG数据的采样率
fs_MIT_BIH = 360
fs_INCART = 257
# 修改预处理的小波去噪与去除基线漂移方式 A， B， C， origin（即原版函数）
TYPE_OF_DENOISE = 'origin'

def compute_level_fs(fs, target_freq=0.5):
    """
    fs: 采样率
    target_freq: 小波分解能“分离出来”的最低频率阈值，0.5Hz为基线漂移的典型上界
    """
    level = int(np.floor(np.log2(fs / target_freq)))
    return max(level, 1)

def denoise_A(signal, wavelet='db4'):
    """
    基于小波多尺度分解（Mallat算法）对ECG信号进行小波去噪，同时一定程度上尝试处理基线漂移
    :param signal: 输入信号
    :param wavelet: 小波基
    :param level: 尺度
    :return: 对ECG进行level层小波动分解后的处理结果
    """
    print('denoise....')

    # 9层分解要求信号长度至少为 2^9=512个点。若SAMPLES2READ 设置较小或信号本身较短，wavedec 会抛出异常。应动态计算最大可用层数：

    level_fs = compute_level_fs(fs=fs_MIT_BIH) # 频率理论上合理
    max_level = pywt.dwt_max_level(len(signal), wavelet) # 考虑信号长度和滤波器长度
    level = min(level_fs, max_level)
    level = max(level, 1) # 至少保证一层
    print(f'\t实际使用分解层数: {level}')


    signal = np.asarray(signal)
    coefficients = pywt.wavedec(data=signal, wavelet=wavelet, level=level, mode='symmetric') # mode为边界拓展模式
    # cA9, cD9, cD8, cD7, cD6, cD5, cD4, cD3, cD2, cD1 = coefficients
    # 系数       频率范围    ECG对应成分
    # cD1        最高频       肌电噪声（不能直接置零）
    # cD2        高频        高频干扰
    # cD3-cD6    中频        QRS主频
    # cD7-cD9    低频        ST段、T波
    # cA9        极低频      基线漂移

    #-------------------------注意对不同频率的信号的处理-------------------------#
    cA = coefficients[0]
    details = coefficients[1:]
    for idx, c in enumerate(details): # details[-1]=cD1（最高频），details[0]=cD_level（最低频细节）。
        print('\tcD{} length {} ,shape {}'.format(level - idx, len(c), c.shape))
    print('\tcA{} length {}, shape {}'.format(level, len(cA), cA.shape))
    # print('\tcD1 length {} ,shape {}'.format(len(cD1), cD1.shape))
    # print('\tcD2 length {} ,shape {}'.format(len(cD2), cD2.shape))
    # print('\tcD3 length {} ,shape {}'.format(len(cD3), cD3.shape))
    # print('\tcD4 length {} ,shape {}'.format(len(cD4), cD4.shape))
    # print('\tcD5 length {} ,shape {}'.format(len(cD5), cD5.shape))
    # print('\tcD6 length {} ,shape {}'.format(len(cD6), cD6.shape))
    # print('\tcD7 length {} ,shape {}'.format(len(cD7), cD7.shape))
    # print('\tcD8 length {} ,shape {}'.format(len(cD8), cD8.shape))
    # print('\tcD9 length {} ,shape {}'.format(len(cD9), cD9.shape))
    # print('\tcA9 length {} ,shape {}'.format(len(cA9), cA9.shape))

    # ---------- 自适应阈值去噪（逐层估计sigma） ----------
    # ==========================
    # 只对高频层做阈值处理,通常 D1-D2 为肌电和高频噪声
    # ==========================
    high_freq_layers = min(2, len(details))
    for i in range(high_freq_layers):
        sigma = np.median(np.abs(details[i])) / 0.6745
        threshold = sigma * np.sqrt(2 * np.log(len(details[i])))  # 噪声标准差估计公式（Mallat公式）
        details[i] = pywt.threshold(details[i],
                                    threshold,
                                    mode='soft')

    # ----------重构为时域信号，同时截断到原始长度 ----------
    # new_coeffs = [np.zeros_like(cA)] + details # 直接对极低频的基线信号置零了，但是这种处理方式在不同的ECG任务中效果可能不用

    # 低频信号的正确处理方式: 平滑基线估计
    baseline = pywt.waverec([cA] + [np.zeros_like(d) for d in details], wavelet, mode='symmetric')
    baseline = baseline[:len(signal)]
    signal_no_baseline = signal - baseline


    new_coeffs =  [np.zeros_like(cA)] + details
    reconstructed = pywt.waverec(new_coeffs,
                                 wavelet,
                                 mode='symmetric')

    reconstructed = reconstructed[:len(signal)]
    final_signal = signal_no_baseline + reconstructed

    return final_signal


def denoise_B(signal, wavelet='db5', fs=fs_MIT_BIH):

    signal = np.asarray(signal, dtype=float)

    # ── 步骤 1：50 Hz 工频────────────────────────
    b_notch, a_notch = iirnotch(50.0, Q=30.0, fs=fs)
    signal = filtfilt(b_notch, a_notch, signal)

    # ── 步骤 2：小波去噪（───────
    max_level = pywt.dwt_max_level(len(signal), wavelet)
    level     = min(int(np.floor(np.log2(fs / 0.3))), max_level)

    coeffs  = pywt.wavedec(signal, wavelet, level=level, mode='symmetric')
    cA      = coeffs[0]
    details = list(coeffs[1:])

    # mode='hard' → mode='garrote'
    for i in range(1, min(4, len(details) + 1)):
        idx   = -i
        d     = details[idx]
        sigma = np.median(np.abs(d)) / 0.6745
        thr   = sigma * np.sqrt(2 * np.log(len(d))) * 0.8
        details[idx] = pywt.threshold(d, thr, mode='garotte')   # ← 唯一改动

    reconstructed = pywt.waverec([cA] + details, wavelet, mode='symmetric')
    reconstructed = reconstructed[:len(signal)]

    # ── 步骤 3：两级中值滤波去基线────────────
    w1 = int(0.7 * fs)  # 0.2 → 0.3
    if w1 % 2 == 0: w1 += 1
    baseline_step1 = medfilt(reconstructed, kernel_size=w1)

    w2 = int(0.9 * fs) # 0.6 → 0.9
    if w2 % 2 == 0: w2 += 1
    baseline_final = medfilt(baseline_step1, kernel_size=w2)
    final_signal = reconstructed - baseline_final

    return final_signal


def denoise_C(signal, wavelet='db5', fs=fs_MIT_BIH):
    signal = np.asarray(signal, dtype=float)


    b_notch, a_notch = iirnotch(50.0, Q=30.0, fs=fs)
    signal = filtfilt(b_notch, a_notch, signal)


    # 使用 0.5Hz 的二阶 Butterworth 高通滤波器
    b_hp, a_hp = butter(2, 0.5, btype='highpass', fs=fs)
    signal = filtfilt(b_hp, a_hp, signal)


    max_level = pywt.dwt_max_level(len(signal), wavelet)

    level = 9
    coeffs = pywt.wavedec(signal, wavelet, level=level, mode='symmetric')


    new_coeffs = [coeffs[0]]  # 保持 cA (低频) 不变
    for i in range(1, len(coeffs)):
        d = coeffs[i]
        level_idx = len(coeffs) - i  # 计算当前是第几层 (cD1 是最后一层)

        sigma = np.median(np.abs(d)) / 0.6745
        thr = sigma * np.sqrt(2 * np.log(len(d)))

        if level_idx <= 2:  # cD1, cD2 (最高频)
            # 软阈值去噪效果更平滑，消除毛刺
            new_coeffs.append(pywt.threshold(d, thr * 1.2, mode='soft'))
        elif level_idx <= 4:  # cD3, cD4
            # Garrote 保持 R 波陡峭度
            new_coeffs.append(pywt.threshold(d, thr * 0.8, mode='garrote'))
        else:
            # 更低频的细节层通常包含 T 波信息，不进行处理或极轻微处理
            new_coeffs.append(d)

    reconstructed = pywt.waverec(new_coeffs, wavelet, mode='symmetric')
    reconstructed = reconstructed[:len(signal)]

    # ── 4. 平滑 (极细微残留) ──────────────
    b_lp, a_lp = butter(2, 40.0, btype='lowpass', fs=fs)
    final_signal = filtfilt(b_lp, a_lp, reconstructed)

    return final_signal

def denoise_origin(signal, wavelet='db5', level=9):
    """
    wavelet denoise preprocess using mallat algorithm
    :param signal: 输入信号
    :param wavelet: 小波基
    :param level: 尺度
    :return:
    """
    print('denoise....')
    # 将时域信号进行9尺度变换到频域，小波基选用db5，返回值即为各尺度系数
    coefficients = pywt.wavedec(data=signal, wavelet=wavelet, level=level)
    cA9, cD9, cD8, cD7, cD6, cD5, cD4, cD3, cD2, cD1 = coefficients
    print('\tcD1 length {} ,shape {}'.format(len(cD1), cD1.shape))
    print('\tcD2 length {} ,shape {}'.format(len(cD2), cD2.shape))
    print('\tcD3 length {} ,shape {}'.format(len(cD3), cD3.shape))
    print('\tcD4 length {} ,shape {}'.format(len(cD4), cD4.shape))
    print('\tcD5 length {} ,shape {}'.format(len(cD5), cD5.shape))
    print('\tcD6 length {} ,shape {}'.format(len(cD6), cD6.shape))
    print('\tcD7 length {} ,shape {}'.format(len(cD7), cD7.shape))
    print('\tcD8 length {} ,shape {}'.format(len(cD8), cD8.shape))
    print('\tcD9 length {} ,shape {}'.format(len(cD9), cD9.shape))
    print('\tcA9 length {} ,shape {}'.format(len(cA9), cA9.shape))

    # denoise using soft threshold
    threshold = (np.median(np.abs(cD1)) / 0.6745) * (np.sqrt(2 * np.log(len(cD1))))

    # 将高频信号cD1、cD2置零
    cD1.fill(0)
    cD2.fill(0)

    # 去除基线漂移, 9层低频信息
    cA9.fill(0)

    # 将其他中低频信号按软阈值公式滤波
    for i in range(1, len(coefficients) - 2):
        coefficients[i] = pywt.threshold(coefficients[i], threshold)

    # 最后对小波系数进行反变换，获得去噪后的信号
    return pywt.waverec(coeffs=coefficients, wavelet=wavelet)

def denoise(signal, type = TYPE_OF_DENOISE):
    print("使用的Denoise类型为：{}".format(type))
    if type == 'A':
        return denoise_A(signal)
    elif type == 'B':
        return denoise_B(signal)
    elif type == 'C':
        return denoise_B(signal)
    elif type == 'origin':
        return denoise_origin(signal)
    else:
        print("不存在的denoise类型，退出......")
        return


class ECGReader(FigureCanvas):
    def __init__(self, file_path, number, length=None):
        """
        MIT-BIT / ST-Petersburg INCART 数据集所在的目录
        支持 format 16（圣彼得堡12导联）和 format 212（MIT-BIH 2导联）
        :param file_path: 数据目录
        :param number: 文件编号
        :param length: 采样点长度（None 表示读取全部）
        """
        self.axes = None
        self.fig = plt.Figure(figsize=(12, 8), dpi=100)
        FigureCanvas.__init__(self, self.fig)

        self.__file_path = file_path
        self.__number = number
        self.__hex_file = self.__file_path + '/' + self.__number + '.hea'
        self.__data_file = self.__file_path + '/' + number + '.dat'
        self.__atr_file  = self.__file_path + '/' + number + '.atr'

        # 头文件信息
        self.num_sig    = None
        self.sig_freq   = None
        self.dformat    = []
        self.gain       = []
        self.bit_res    = []
        self.zero_value = []
        self.first_value = []
        self.lead       = []

        # 数据
        self.SAMPLES2READ = length
        self.data = None
        self.time = None

        # 注释
        self.atr_time = []
        self.annotd   = None

    # ------------------------------------------------------------------
    def load_hea(self):
        """读取 .hea 头文件"""
        print("loading the ecg hea of No." + self.__number)

        with open(self.__hex_file, "r") as f:
            line = f.readline()
            z = line.split()
            self.num_sig  = int(z[1])
            self.sig_freq = int(z[2])
            print('\tnumber of signals {}, sample rate of data {}'.format(
                self.num_sig, self.sig_freq))

            for i in range(self.num_sig):
                line = f.readline()
                z = line.split()
                self.dformat.append(int(z[1]))
                self.gain.append(int(z[2]))
                self.bit_res.append(int(z[3]))
                self.zero_value.append(int(z[4]))
                self.first_value.append(int(z[5]))
                self.lead.append(z[8])

        print('\tformat:', self.dformat)
        print('\tnumber of integers per mV:', self.gain)
        print('\tbit resolution:', self.bit_res)
        print('\tinteger value of ECG zero point:', self.zero_value)
        print('\tfirst integer value of signal:', self.first_value)
        print('\tlead:', self.lead)

    # ------------------------------------------------------------------
    def load_data(self):
        """
        读取 .dat 数据文件。
        自动根据 dformat 选择解析方式：
          - format 16：16位有符号整数，每个导联2字节，多导联交错存储
          - format 212：3字节存2个信号（MIT-BIH 原始格式）
        解析完成后 self.data 形状统一为 (SAMPLES2READ, num_sig)，
        下游代码通过 data[:, 0] / data[:, 1] 取前两路导联，无需修改。
        """
        print("loading the ecg dat of No." + self.__number)

        with open(self.__data_file, "rb") as f:
            byte_array = f.read()
        print('\traw data length:', len(byte_array))

        fmt = self.dformat[0]  # 所有导联格式相同时取第一个

        # ── Format 16：16-bit signed int，多导联交错 ──────────────────
        if fmt == 16:
            raw = np.frombuffer(byte_array, dtype=np.int16)
            # 每帧 num_sig 个采样值，交错排列
            total_frames = len(raw) // self.num_sig
            raw = raw[:total_frames * self.num_sig].reshape(total_frames, self.num_sig)

            if self.SAMPLES2READ is None:
                self.SAMPLES2READ = total_frames
            else:
                self.SAMPLES2READ = min(self.SAMPLES2READ, total_frames)

            raw = raw[:self.SAMPLES2READ].astype(np.float64)

            # 校验首值（仅校验前两路，避免 first_value 列数不匹配）
            for ch in range(min(self.num_sig, len(self.first_value))):
                if abs(raw[0, ch] - self.first_value[ch]) > 1:
                    print(f"\t警告: 第{ch}导联首值不匹配 "
                          f"(读到 {raw[0, ch]}, 期望 {self.first_value[ch]})")

            # 减去零点、除以增益 → mV
            self.data = np.zeros((self.SAMPLES2READ, self.num_sig))
            for ch in range(self.num_sig):
                self.data[:, ch] = (raw[:, ch] - self.zero_value[ch]) / self.gain[ch]

            self.time = np.linspace(0, self.SAMPLES2READ - 1,
                                    self.SAMPLES2READ) / self.sig_freq

        # ── Format 212：3字节存2路信号（MIT-BIH）────────────────────
        elif fmt == 212:
            raw_u8 = np.frombuffer(byte_array, dtype=np.uint8)
            A = raw_u8.reshape(int(raw_u8.shape[0] / 3), 3)
            if self.SAMPLES2READ is None:
                self.SAMPLES2READ = A.shape[0]
            A = A[:self.SAMPLES2READ].astype(np.uint32)

            self.data = np.zeros((self.SAMPLES2READ, 2))
            self.data[:, 0] = ((A[:, 1] & 0x0f) << 8) + A[:, 0]
            self.data[:, 1] = ((A[:, 1] & 0xf0) << 4) + A[:, 2]

            # 符号扩展（12-bit 有符号）
            self.data[:, 0][self.data[:, 0] >= 2048] -= 4096
            self.data[:, 1][self.data[:, 1] >= 2048] -= 4096

            if self.num_sig == 2:
                self.data[:, 0] = (self.data[:, 0] - self.zero_value[0]) / self.gain[0]
                self.data[:, 1] = (self.data[:, 1] - self.zero_value[1]) / self.gain[1]
                self.time = np.linspace(0, self.SAMPLES2READ - 1,
                                        self.SAMPLES2READ) / self.sig_freq
            elif self.num_sig == 1:
                M = []
                self.data[:, 0] -= self.zero_value[0]
                self.data[:, 1] -= self.zero_value[1]
                for i in range(self.data.shape[0]):
                    M.append(self.data[:, 0][i])
                    M.append(self.data[:, 1][i])
                M.append(0)
                del M[0]
                self.data = np.array(M) / self.gain[0]
                self.time = np.linspace(0, 2 * self.SAMPLES2READ - 1,
                                        2 * self.SAMPLES2READ) / self.sig_freq
            else:
                print("\t不支持 format 212 下超过2路信号的排列方式")

        else:
            raise NotImplementedError(f"暂不支持 format {fmt}，请联系开发者扩展。")

        print('\tReal first value {}, unit mV'.format(self.data[0, :2]))

    # ------------------------------------------------------------------
    def load_atr(self):
        """
        读取 .atr 注释文件。
        若文件不存在则跳过，避免崩溃。
        """
        import os
        if not os.path.exists(self.__atr_file):
            print(f"\t注释文件 {self.__atr_file} 不存在，跳过注释加载。")
            self.atr_time = np.array([])
            self.annotd   = np.array([])
            return

        print("loading the ecg atr of No." + self.__number)

        with open(self.__atr_file, "rb") as f:
            byte_array = f.read()
        print('\tatr length:', len(byte_array))

        raw_data = np.frombuffer(byte_array, dtype=np.uint8)
        A = raw_data.reshape(int(raw_data.shape[0] / 2), 2).astype(np.uint32)

        annot = []
        i = 0
        while i < A.shape[0]:
            annoth = A[i, 1] >> 2
            if annoth == 59:
                annot.append(A[i + 3, 1] >> 2)
                self.atr_time.append(
                    A[i + 2, 0] + (A[i + 2, 1] << 8) +
                    (A[i + 1, 0] << 16) + (A[i + 1, 1] << 24))
                i += 3
            elif annoth in (60, 61, 62):
                pass
            elif annoth == 63:
                hilfe = ((A[i, 1] & 3) << 8) + A[i, 0]
                hilfe = hilfe + hilfe % 2
                i += int(hilfe / 2)
            else:
                self.atr_time.append(((A[i, 1] & 3) << 8) + A[i, 0])
                annot.append(A[i, 1] >> 2)
            i += 1

        if len(annot) > 0:
            del annot[-1]
        if len(self.atr_time) > 0:
            del self.atr_time[-1]

        self.atr_time = np.cumsum(np.array(self.atr_time)) / self.sig_freq

        ind = np.where(self.atr_time <= self.time[-1])[0]
        self.atr_time = self.atr_time[ind]
        self.annotd   = np.round(np.array(annot)[ind])

    # ------------------------------------------------------------------
    def plt_ecg(self):
        """绘制心电图（仅显示前2路导联）"""
        self.fig.subplots_adjust(left=0.1, right=0.95, bottom=0.15, hspace=0.7)

        n_plot = min(self.num_sig, 2)

        if n_plot == 2:
            self.axes = self.fig.add_subplot(211)
        else:
            self.axes = self.fig.add_subplot(111)

        self.axes.plot(self.time, self.data[:, 0], linewidth="0.5", c="r")
        self.axes.set_xlim(self.time[0], self.time[-1])
        self.axes.set_xlabel("Time / s")
        self.axes.set_ylabel("Voltage / mV({})".format(self.lead[0]))
        self.axes.set_title("ECG signal")
        if self.annotd is not None:
            for i in range(len(self.atr_time)):
                self.axes.text(self.atr_time[i], 0, str(self.annotd[i]))

        if n_plot == 2:
            self.axes = self.fig.add_subplot(212)
            self.axes.plot(self.time, self.data[:, 1], linewidth="0.5", c="b")
            self.axes.set_xlim(self.time[0], self.time[-1])
            self.axes.set_xlabel("Time / s")
            self.axes.set_ylabel("Voltage / mV({})".format(self.lead[1]))
            self.axes.set_title("ECG signal")
            if self.annotd is not None:
                for i in range(len(self.atr_time)):
                    self.axes.text(self.atr_time[i], 0, str(self.annotd[i]))