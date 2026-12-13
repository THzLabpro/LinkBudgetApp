"""Edit a local copy of a sensitivity table and paste spreadsheet cell ranges."""
import csv
import io

import pandas as pd
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QLabel, QLineEdit,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)
from .device_profiles import DeviceProfile, PROFILE_COLUMNS, device_profile_rows, profile_from_frame

LABELS = ('设备', '信道 (GHz)', '占用 (GHz)', '调制', '发射 (dBm)', '门限 (dBm)', '速率 (Gbps)',
          '下限 (GHz)', '上限 (GHz)', '备注', '频段 (GHz)')


class PasteTable(QTableWidget):
    def keyPressEvent(self, event):
        if event.matches(QKeySequence.StandardKey.Paste):
            self.paste(QApplication.clipboard().text())
        else:
            super().keyPressEvent(event)

    def paste(self, text):
        rows = list(csv.reader(io.StringIO(text), delimiter='\t'))
        if rows and (rows[0] == PROFILE_COLUMNS or tuple(rows[0]) == LABELS):
            rows.pop(0)
        start, left = max(0,self.currentRow()), max(0,self.currentColumn())
        self.setRowCount(max(self.rowCount(),start+len(rows)))
        for i,row in enumerate(rows,start):
            for j,value in enumerate(row,left):
                if j < self.columnCount():
                    self.setItem(i,j,QTableWidgetItem(value))


class ProfileEditor(QDialog):
    def __init__(self, end, parent=None):
        super().__init__(parent)
        self.setWindowTitle('灵敏度表')
        self.resize(930,450)
        layout = QVBoxLayout(self)
        self.name = QLineEdit(end.rate_profile_name or '自定义设备')
        layout.addWidget(self.name)
        self.table = PasteTable(0,len(LABELS))
        self.table.setHorizontalHeaderLabels(LABELS)
        layout.addWidget(self.table)
        rows = device_profile_rows(DeviceProfile(self.name.text(), list(end.rate_profiles)))
        self.table.setRowCount(max(1,len(rows)))
        for i,row in enumerate(rows):
            for j,key in enumerate(PROFILE_COLUMNS):
                self.table.setItem(i,j,QTableWidgetItem(str(row[key])))
        add = QPushButton('添加档位')
        add.clicked.connect(lambda: self.table.setRowCount(self.table.rowCount()+1))
        layout.addWidget(add)
        self.error = QLabel(wordWrap=True)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText('确定')
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('取消')
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def accept(self):
        rows = []
        for i in range(self.table.rowCount()):
            cells = [self.table.item(i,j) for j in range(self.table.columnCount())]
            data = {key:item.text().strip() for key,item in zip(PROFILE_COLUMNS,cells) if item and item.text().strip()}
            if data:
                data['device_name'] = self.name.text().strip()
                rows.append(data)
        try:
            self.profile = profile_from_frame(pd.DataFrame(rows), '方案内编辑')
        except (TypeError, ValueError) as exc:
            self.error.setText(str(exc))
            return
        super().accept()
