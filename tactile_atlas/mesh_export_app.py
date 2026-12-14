"""Offline native-resolution mesh export; no camera or motion connection."""
import sys
import time
from pathlib import Path
from PySide6.QtCore import QProcess
from PySide6.QtWidgets import (QApplication,QWidget,QVBoxLayout,QLabel,QPushButton,
                               QFileDialog,QCheckBox,QPlainTextEdit)


class MeshExporter(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('GelSight • Native mesh export')
        self.resize(740,520)
        self.source = None
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)
        layout = QVBoxLayout(self)
        label = QLabel('Export every original depth sample as a 3D mesh.\n'
                       'Large captures can produce 16 million triangles and hundreds of MB per mesh.\n'
                       'Height/normal textures remain 3000 × 2000; mesh detail follows the source.')
        label.setWordWrap(True); layout.addWidget(label)
        self.choose = QPushButton('Choose capture or collection folder…')
        self.choose.clicked.connect(self.select_source); layout.addWidget(self.choose)
        self.source_label = QLabel('No folder selected'); layout.addWidget(self.source_label)
        self.full = QCheckBox('Include the entire sensor (otherwise use the recorded contact ROI)')
        self.full.setChecked(True); layout.addWidget(self.full)
        self.rebuild = QCheckBox('Reconstruct again from original RGB + matching untouched reference')
        layout.addWidget(self.rebuild)
        self.run = QPushButton('Export native mesh + 3K × 2K maps…')
        self.run.setEnabled(False); self.run.clicked.connect(self.export); layout.addWidget(self.run)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); layout.addWidget(self.log)

    def select_source(self):
        chosen = QFileDialog.getExistingDirectory(self,'Capture or collection folder')
        if chosen:
            self.source = Path(chosen)
            self.source_label.setText(chosen)
            self.run.setEnabled(True)

    def export(self):
        parent = QFileDialog.getExistingDirectory(self,'Save exports inside this folder')
        if not parent: return
        output = Path(parent)/f'native-mesh-{time.time_ns()}'
        args = ['-m','tactile_atlas.mesh_export',str(self.source),str(output)]
        if not (self.source/'rgb.png').exists(): args += ['--batch']
        if self.full.isChecked(): args += ['--full-sensor']
        if self.rebuild.isChecked(): args += ['--reconstruct-rgb']
        self.process.setWorkingDirectory(str(Path(__file__).resolve().parents[1]))
        self.log.appendPlainText(f'Writing to {output}')
        for widget in (self.run,self.choose,self.full,self.rebuild): widget.setEnabled(False)
        self.process.start(sys.executable,args)

    def read_output(self):
        self.log.appendPlainText(bytes(self.process.readAllStandardOutput()).decode(errors='replace').strip())

    def finished(self,code,status):
        self.log.appendPlainText('Export complete.' if code == 0 else 'Export failed; see details above.')
        for widget in (self.run,self.choose,self.full,self.rebuild): widget.setEnabled(True)

    def process_error(self,error):
        self.log.appendPlainText(self.process.errorString())
        if error == QProcess.FailedToStart:
            self.finished(-1,None)

    def closeEvent(self,event):
        if self.process.state() != QProcess.NotRunning:
            self.log.appendPlainText('Export is still writing. Keep this window open until it finishes.')
            event.ignore()
        else: event.accept()


def main():
    app = QApplication(sys.argv)
    window = MeshExporter(); window.show()
    sys.exit(app.exec())


if __name__ == '__main__': main()
