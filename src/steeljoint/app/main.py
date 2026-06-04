import sys
from PySide6.QtWidgets import QApplication
from steeljoint.app.main_window import MainWindow

def main() -> None:
    """Bootstrap entry point for PySide6 application."""
    app = QApplication(sys.argv)
    
    # Premium commercial dark mode stylesheet (Idea Statica standard)
    dark_stylesheet = """
    QMainWindow {
        background-color: #121214;
        color: #e2e8f0;
    }
    
    QWidget {
        font-family: 'Segoe UI', 'Outfit', 'Inter', sans-serif;
        color: #e2e8f0;
    }
    
    /* Left, Center, Right layouts background */
    QSplitter::handle {
        background-color: #2d2d34;
        width: 2px;
        height: 2px;
    }
    
    /* Tree and Tables */
    QTreeView, QTableWidget {
        background-color: #16161a;
        color: #e2e8f0;
        border: 1px solid #2d2d34;
        border-radius: 6px;
        gridline-color: #25252b;
        font-size: 12px;
    }
    
    QTreeView::item:hover, QTableWidget::item:hover {
        background-color: #2b3b4e;
        color: white;
    }
    
    QTreeView::item:selected, QTableWidget::item:selected {
        background-color: #3182ce;
        color: white;
        font-weight: bold;
    }
    
    QHeaderView::section {
        background-color: #1e1e24;
        color: #cbd5e0;
        padding: 8px;
        border: 1px solid #25252b;
        font-weight: bold;
        font-size: 11px;
    }
    
    /* Tabs Panel */
    QTabWidget::pane {
        border: 1px solid #2d2d34;
        background-color: #1c1c21;
        border-radius: 6px;
        padding: 4px;
    }
    
    QTabBar::tab {
        background-color: #16161a;
        color: #718096;
        padding: 8px 16px;
        border: 1px solid #2d2d34;
        border-bottom: none;
        border-top-left-radius: 4px;
        border-top-right-radius: 4px;
        font-weight: bold;
        font-size: 11px;
    }
    
    QTabBar::tab:selected {
        background-color: #1c1c21;
        color: #3182ce;
        border-bottom: 2px solid #3182ce;
    }
    
    QTabBar::tab:hover {
        background-color: #2d2d34;
        color: #e2e8f0;
    }
    
    /* Monospaced Log Console */
    QTextEdit {
        background-color: #0c0c0e;
        color: #a0aec0;
        border: 1px solid #2d2d34;
        border-radius: 6px;
        font-family: 'Consolas', 'Courier New', monospace;
        font-size: 11px;
        padding: 6px;
    }
    
    /* Buttons */
    QPushButton {
        background-color: #2d3748;
        color: #e2e8f0;
        border: 1px solid #4a5568;
        border-radius: 4px;
        padding: 6px 12px;
        font-weight: bold;
        font-size: 11px;
    }
    
    QPushButton:hover {
        background-color: #4a5568;
        border-color: #718096;
    }
    
    QPushButton:pressed {
        background-color: #1a202c;
    }
    
    /* Ribbon/Toolbar specific action button */
    QPushButton#BtnCalculate {
        background-color: #2b6cb0;
        border: 1px solid #3182ce;
        color: white;
    }
    
    QPushButton#BtnCalculate:hover {
        background-color: #3182ce;
    }
    
    QPushButton#BtnCalculate:pressed {
        background-color: #2c5282;
    }
    
    /* Inputs */
    QLineEdit {
        background-color: #16161a;
        border: 1px solid #2d2d34;
        border-radius: 4px;
        padding: 5px;
        color: #e2e8f0;
        font-size: 12px;
    }
    
    QLineEdit:focus {
        border: 1px solid #3182ce;
    }
    
    QComboBox {
        background-color: #16161a;
        border: 1px solid #2d2d34;
        border-radius: 4px;
        padding: 5px;
        color: #e2e8f0;
        font-size: 12px;
        min-width: 80px;
    }
    
    QComboBox::drop-down {
        border-left: 1px solid #2d2d34;
    }
    
    QComboBox:focus {
        border: 1px solid #3182ce;
    }
    
    QCheckBox {
        spacing: 5px;
        font-weight: bold;
        font-size: 11px;
    }
    
    /* Labels & Headers */
    QLabel {
        font-weight: bold;
        color: #cbd5e0;
        font-size: 11px;
    }
    
    QGroupBox {
        border: 1px solid #2d2d34;
        border-radius: 6px;
        margin-top: 12px;
        padding: 10px;
    }
    
    QGroupBox::title {
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 10px;
        padding: 0 4px;
        color: #3182ce;
        font-weight: bold;
        font-size: 12px;
    }
    
    /* Dashboard Widget & Cards */
    QFrame#DashboardFrame {
        background-color: #16161a;
        border: 1px solid #2d2d34;
        border-radius: 6px;
        padding: 8px;
    }
    
    QFrame.DashboardCard {
        background-color: #1e1e24;
        border: 1px solid #2d2d34;
        border-radius: 6px;
        padding: 6px;
    }
    
    QLabel.DashboardTitle {
        color: #718096;
        font-size: 9px;
        font-weight: bold;
        text-transform: uppercase;
    }
    
    QLabel.DashboardValue {
        color: #e2e8f0;
        font-size: 14px;
        font-weight: bold;
    }
    """
    
    app.setStyleSheet(dark_stylesheet)
    
    window = MainWindow()
    window.setWindowTitle("SteelJoint CBFEM Pro — Commercial Edition")
    window.show()
    
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
