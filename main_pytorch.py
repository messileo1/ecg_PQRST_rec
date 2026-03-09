# -*- coding: utf-8 -*-
import os
import sys
from collections import Counter

import joblib
import numpy as np
import torch
from PyQt5.QtCore import pyqtSignal, QObject, QTimer
from PyQt5.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QFileDialog

from ecg_canvas import DoubleCanvas, Signal, SingleCanvas
from ecg_detect import ECGDetect
from ecg_reader import ECGReader, denoise

from ui.ui_main import Ui_MainWindow
from ecg_model_pytorch import ECGCNN, DEVICE


def clear_layout(layout):
    """
    清空布局中的所有部件
    """
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.deleteLater()


def load_model():
    """
    加载 CNN 网络（PyTorch 版）
    对应原版 tf.keras.models.load_model(...)
    """
    project_path    = os.path.dirname(os.path.abspath(__file__))
    best_model_path = os.path.join(project_path, 'best_ecg_model.pth')  # 原 best_ecg_model.h5
    scaler_path     = os.path.join(project_path, 'ecg_scaler.pkl')

    print('Import the pre-trained model, skip the training process')

    # 实例化模型并加载权重
    model = ECGCNN(num_classes=5).to(DEVICE)
    checkpoint = torch.load(best_model_path, map_location=DEVICE)
    # model.load_state_dict(checkpoint['model_state_dict'])
    model.load_state_dict(checkpoint)
    model.eval()   # 切换到推理模式（关闭 Dropout）

    print(f"模型已加载: {best_model_path}，使用设备: {DEVICE}")

    # 加载归一化 scaler
    scaler = None
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        print(f"Scaler 已加载: {scaler_path}")
    else:
        print(f"警告: 未找到 {scaler_path}，推理时将跳过归一化（与训练不一致，可能影响精度）")

    return model, scaler


class UIMain(QMainWindow):
    """
    UI 界面（PyTorch 版，界面逻辑与原版完全一致）
    """
    data_send = pyqtSignal(np.ndarray)

    def __init__(self):
        super().__init__()
        self.reader = None
        self.interval = 5
        self.read_length = 360 * self.interval
        self.current_index = None
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        # 加载 CNN 网络和 scaler
        self.model, self.scaler = load_model()

        # 点击按钮打开文件对话框
        self.ui.btn_open_file.clicked.connect(self.open_file_dialog)

        # 初始化布局
        self.orginal_signal_layout = QVBoxLayout()
        self.denoise_layout        = QVBoxLayout()
        self.qrs_layout            = QVBoxLayout()
        self.p_layout              = QVBoxLayout()
        self.t_layout              = QVBoxLayout()
        self.ui.gbx_orginal_signal.setLayout(self.orginal_signal_layout)
        self.ui.gbx_denoise.setLayout(self.denoise_layout)
        self.ui.gbx_qrs.setLayout(self.qrs_layout)
        self.ui.gbx_p.setLayout(self.p_layout)
        self.ui.gbx_t.setLayout(self.t_layout)

        # 信号与槽
        self.emitter = MySignalEmitter()
        self.timer   = QTimer()
        self.timer.timeout.connect(self.timer_function)
        self.emitter.data_send.connect(self.process_data)

    def open_file_dialog(self):
        """
        打开文件对话框
        """
        file_dialog = QFileDialog(self)
        file_dialog.setFileMode(QFileDialog.ExistingFile)
        file_dialog.setViewMode(QFileDialog.Detail)
        file_dialog.setNameFilter("DAT 文件 (*.dat)")

        if file_dialog.exec_():
            selected_file = file_dialog.selectedFiles()[0]
            print("选择的文件:", selected_file)
            file_name = os.path.basename(selected_file)
            file_name_without_extension = os.path.splitext(file_name)[0]
            print("选择的文件名（不带后缀）:", file_name_without_extension)
            self.process(file_name_without_extension)

    def process(self, number):
        # 1. 加载原始信号
        self.reader = ECGReader('./mit-bih-arrhythmia-database-1.0.0', number)
        self.reader.load_hea()
        self.reader.load_data()
        self.reader.load_atr()

        all_data = self.reader.data[:, 0]
        print('读取到数据总长度为：', len(all_data))

        self.current_index = 0

        if self.timer.isActive():
            self.timer.stop()

        self.timer_function()
        self.timer.start(self.interval * 1000)

    def process_data(self, data):
        # 清空布局
        clear_layout(self.orginal_signal_layout)
        clear_layout(self.denoise_layout)
        clear_layout(self.qrs_layout)
        clear_layout(self.p_layout)
        clear_layout(self.t_layout)

        # 绘制原始波形
        ecg_canvas = DoubleCanvas(
            Signal(data[:, 0], "ECG signal",
                   "sample point",
                   "Voltage / mV({})".format(self.reader.lead[0])),
            Signal(data[:, 1], "ECG signal",
                   "sample point",
                   "Voltage / mV({})".format(self.reader.lead[1])))
        ecg_canvas.plt()
        self.orginal_signal_layout.addWidget(ecg_canvas)

        data = data[:, 0]

        # 2. 去噪，显示去噪前后对比图
        rdata = denoise(data)

        compare_canvas = DoubleCanvas(
            Signal(data,  "ECG signal",              "sample point", "Voltage / mV"),
            Signal(rdata, "ECG signal after denoise", "sample point", "Voltage / mV"))
        compare_canvas.plt()
        self.denoise_layout.addWidget(compare_canvas)

        # 3. QRS、P、T 波检测
        detect = ECGDetect(rdata)

        # 3.1 QRS 波查找
        heart_beat, q_loca, r_loca, s_loca = detect.find_qrs()

        self.write_heart_beat_data_to_file(heart_beat)
        self.ui.let_heart_beat.setText(str(int(heart_beat)))

        # 3.3 绘制 QRS 波形
        qrs_canvas = SingleCanvas(
            Signal([rdata, q_loca, r_loca, s_loca],
                   "ECG signal and QRS", "sample point", "Voltage / mV"))
        qrs_canvas.plt()
        self.qrs_layout.addWidget(qrs_canvas)

        # 3.4 P、T 波查找
        p_loca, p_loca_begin, p_loca_end, t_loca, t_loca_begin, t_loca_end = detect.find_pt()

        # 3.5 绘制 P 波形
        p_canvas = SingleCanvas(
            Signal([rdata, p_loca, p_loca_begin, p_loca_end],
                   "ECG signal and P", "sample point", "Voltage / mV"))
        p_canvas.plt()
        self.p_layout.addWidget(p_canvas)

        # 3.6 绘制 T 波形
        t_canvas = SingleCanvas(
            Signal([rdata, t_loca, t_loca_begin, t_loca_end],
                   "ECG signal and T", "sample point", "Voltage / mV"))
        t_canvas.plt()
        self.t_layout.addWidget(t_canvas)

        # 4. 预测（PyTorch 版）
        X_test = []
        r_index = np.where(r_loca)[0]
        for index in r_index:
            if index >= 99 and (index + 201) <= len(rdata):
                X_test.append(rdata[index - 99:index + 201])

        if len(X_test) == 0:
            print("警告: 未检测到有效 R 波片段，跳过预测")
            self.ui.let_class.setText("--")
            return

        X_test = np.array(X_test)          # (N, 300)
        print('测试集 shape:', X_test.shape)

        # 归一化（与训练时保持一致）
        if self.scaler is not None:
            X_test = self.scaler.transform(X_test)

        # ── PyTorch 推理（替换原版 np.argmax(model.predict(...))）──
        X_tensor = torch.FloatTensor(X_test).unsqueeze(1).to(DEVICE)  # (N, 1, 300)
        with torch.no_grad():
            logits = self.model(X_tensor)                              # (N, 5)
            Y_test = logits.argmax(dim=1).cpu().numpy()               # (N,)

        # 取出现次数最多的类别（与原版逻辑一致）
        counter = Counter(Y_test)
        most_common_index, count = counter.most_common(1)[0]
        ecg_class_set = ['N', 'A', 'V', 'L', 'R']
        print("出现次数最多的索引:", most_common_index)
        print("出现次数:", count)
        result = ecg_class_set[most_common_index]
        print('预测结果', result)
        self.ui.let_class.setText(result)

    def write_heart_beat_data_to_file(self, heart_beat_data):
        try:
            with open("a.txt", "a+", encoding="utf-8") as f:
                f.write(str(heart_beat_data) + '\n')
                f.flush()
        except Exception as e:
            print("写入文件失败:", e)

    def timer_function(self):
        """
        定时任务，每 interval 秒执行一次
        """
        end_index = self.current_index + self.read_length
        data = self.reader.data[self.current_index:end_index]
        self.emitter.data_send.emit(data)

        self.current_index = end_index
        if end_index >= len(self.reader.data[:, 0]):
            self.timer.stop()


class MySignalEmitter(QObject):
    data_send = pyqtSignal(np.ndarray)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    ui  = UIMain()
    ui.show()
    sys.exit(app.exec_())
