from __future__ import annotations
import csv, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt, QProcess
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFrame, QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QGridLayout, QStackedWidget, QComboBox, QPlainTextEdit,
    QProgressBar, QTableWidget, QTableWidgetItem, QHeaderView, QMessageBox,
    QSplitter, QFileDialog
)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

ROOT = Path(__file__).resolve().parents[1]

def rows(rel):
    p = ROOT / rel
    if not p.exists() or p.stat().st_size == 0:
        return []
    try:
        with p.open(newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []

def fnum(v, default=np.nan):
    try: return float(v)
    except (TypeError, ValueError): return default

def fmt(v, n=2):
    x = fnum(v)
    return "—" if not np.isfinite(x) else f"{x:,.{n}f}"

class Plot(QFrame):
    def __init__(self, title, subtitle=""):
        super().__init__(); self.setObjectName("panel")
        l=QVBoxLayout(self); l.setContentsMargins(14,12,14,10); l.setSpacing(4)
        t=QLabel(title); t.setObjectName("panelTitle"); l.addWidget(t)
        if subtitle:
            s=QLabel(subtitle); s.setObjectName("muted"); l.addWidget(s)
        self.fig=Figure(figsize=(6,3), dpi=100, facecolor="white")
        self.canvas=FigureCanvas(self.fig); self.canvas.setMinimumHeight(230); l.addWidget(self.canvas)

class Metric(QFrame):
    def __init__(self, title):
        super().__init__(); self.setObjectName("metric")
        l=QVBoxLayout(self); l.setContentsMargins(14,12,14,12); l.setSpacing(4)
        self.t=QLabel(title); self.t.setObjectName("metricLabel")
        self.v=QLabel("—"); self.v.setObjectName("metricValue")
        self.s=QLabel(""); self.s.setObjectName("muted")
        l.addWidget(self.t); l.addWidget(self.v); l.addWidget(self.s)
    def set(self, value, sub=""):
        self.v.setText(str(value)); self.s.setText(sub)

class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Battery Thermal Digital Twin | Battery Digital Twin Console")
        self.resize(1440,900); self.setMinimumSize(1080,700)
        self.proc=QProcess(self); self.proc.setWorkingDirectory(str(ROOT))
        self.proc.readyReadStandardOutput.connect(self.stdout)
        self.proc.readyReadStandardError.connect(self.stderr)
        self.proc.finished.connect(self.finished)
        self.proc.errorOccurred.connect(self.proc_error)
        self.action=""
        self.build_ui(); self.refresh_all()

    def shell(self,title,desc):
        w=QWidget(); v=QVBoxLayout(w); v.setContentsMargins(24,20,24,18); v.setSpacing(12)
        a=QLabel(title); a.setObjectName("pageTitle"); v.addWidget(a)
        b=QLabel(desc); b.setObjectName("pageDesc"); b.setWordWrap(True); v.addWidget(b)
        return w,v

    def table(self, headers):
        t=QTableWidget(0,len(headers)); t.setHorizontalHeaderLabels(headers)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        t.verticalHeader().hide(); t.setAlternatingRowColors(True); t.setMinimumHeight(150)
        return t

    def add_table_rows(self,t,data):
        t.setRowCount(len(data))
        for i,row in enumerate(data):
            for j,x in enumerate(row):
                c=QTableWidgetItem(str(x)); c.setFlags(c.flags() & ~Qt.ItemIsEditable); t.setItem(i,j,c)

    def build_ui(self):
        root=QWidget(); self.setCentralWidget(root); outer=QHBoxLayout(root); outer.setContentsMargins(0,0,0,0); outer.setSpacing(0)
        side=QFrame(); side.setObjectName("sidebar"); side.setFixedWidth(252); sl=QVBoxLayout(side); sl.setContentsMargins(16,22,16,16); sl.setSpacing(9)
        brand_card=QFrame(); brand_card.setObjectName("brandCard")
        brand_layout=QVBoxLayout(brand_card); brand_layout.setContentsMargins(12,12,12,12); brand_layout.setSpacing(5)
        b=QLabel("BATTERY THERMAL"); b.setObjectName("brand"); b.setWordWrap(True)
        b.setAlignment(Qt.AlignLeft | Qt.AlignVCenter); brand_layout.addWidget(b)
        ss=QLabel("PHYSICS–AI DIGITAL TWIN"); ss.setObjectName("brandSub"); ss.setWordWrap(True)
        ss.setAlignment(Qt.AlignLeft | Qt.AlignVCenter); brand_layout.addWidget(ss)
        sl.addWidget(brand_card); sl.addSpacing(12)
        self.nav=[]
        for label,i in [("Research overview",0),("Thermal field",1),("CUDA V1–V5",2),("Streams analysis",3),("Physics–AI",4),("NASA validation",5),("Digital Twin runner",6),("Build & console",7)]:
            x=QPushButton(label); x.setObjectName("nav"); x.setCheckable(True); x.clicked.connect(lambda _,k=i:self.goto(k)); sl.addWidget(x); self.nav.append(x)
        self.nav[0].setChecked(True); sl.addStretch()
        self.gpu=QLabel("GPU STATUS · checking"); self.gpu.setObjectName("gpu"); self.gpu.setWordWrap(True); sl.addWidget(self.gpu)
        note=QLabel("Standalone desktop application\nUses this repository's CSV artifacts and original CUDA executable."); note.setObjectName("sideNote"); note.setWordWrap(True); sl.addWidget(note)
        outer.addWidget(side)
        main=QWidget(); ml=QVBoxLayout(main); ml.setContentsMargins(0,0,0,0); ml.setSpacing(0)
        top=QFrame(); top.setObjectName("top"); tl=QHBoxLayout(top); tl.setContentsMargins(22,10,22,10)
        t=QLabel("Digital Twin demonstration workspace"); t.setObjectName("topTitle"); tl.addWidget(t); tl.addStretch()
        self.state=QLabel("RESULTS VIEW"); self.state.setObjectName("status"); tl.addWidget(self.state); ml.addWidget(top)
        self.pages=QStackedWidget()
        for fn in [self.overview_page,self.thermal_page,self.cuda_page,self.stream_page,self.ai_page,self.nasa_page,self.twin_page,self.console_page]:
            self.pages.addWidget(fn())
        ml.addWidget(self.pages,1); outer.addWidget(main,1)
        self.setStyleSheet(STYLE); self.statusBar().showMessage(f"Source repository: {ROOT}")

    def goto(self,i):
        self.pages.setCurrentIndex(i)
        for j,x in enumerate(self.nav): x.setChecked(j==i)
        self.refresh_all()

    def overview_page(self):
        w,v=self.shell("Research overview","Conference landing page · recorded experimental artifacts from the supplied repository. Values shown here are sourced from CSV files, not newly generated.")
        g=QGridLayout(); g.setSpacing(10); self.m={}
        for i,(k,title) in enumerate([
            ("speed","V5 Halo speedup · 2048²"),("time","V5 Halo execution · 2048²"),
            ("bw","V5 Halo bandwidth · 2048²"),("rmse","Residual MLP RMSE · 5 seeds")
        ]):
            self.m[k]=Metric(title); g.addWidget(self.m[k],0,i)
        v.addLayout(g)
        split=QSplitter(Qt.Horizontal)
        self.ov_perf=Plot("V1–V5 CUDA execution time","2048 × 2048 · CPU, GPU, tiled and halo")
        self.ov_ai=Plot("Five-seed AI accuracy","RMSE mean ± standard deviation")
        split.addWidget(self.ov_perf); split.addWidget(self.ov_ai); v.addWidget(split,1)
        box=QFrame(); box.setObjectName("notice"); bl=QVBoxLayout(box)
        q=QLabel("Scientific reporting note"); q.setObjectName("panelTitle"); bl.addWidget(q)
        n=QLabel("The supplied NASA validation summary file is empty. The V1–V4 validation summary reports model temperatures outside the NASA experimental range. The NASA validation page presents this discrepancy transparently; it must not be described as successful validation."); n.setWordWrap(True); n.setObjectName("noticeText"); bl.addWidget(n); v.addWidget(box)
        return w

    def thermal_page(self):
        w,v=self.shell("Thermal field visualization","Saved 256 × 256 field loaded from results/thermal_map.csv. The color scale uses the numeric values stored in that artifact.")
        self.heat=Plot("Exported thermal field","Source: results/thermal_map.csv")
        v.addWidget(self.heat,1); self.heat_meta=QLabel(""); self.heat_meta.setObjectName("muted"); v.addWidget(self.heat_meta)
        return w

    def cuda_page(self):
        w,v=self.shell("CUDA optimization · V1–V5","Cross-version comparison of the checked-in benchmark artifacts. Select the 2048² view for the summary used in the conference talk.")
        row=QHBoxLayout(); row.addWidget(QLabel("Grid size"))
        self.grid_sel=QComboBox(); self.grid_sel.addItems(["256","512","1024","2048"]); self.grid_sel.setCurrentText("2048")
        self.grid_sel.currentTextChanged.connect(self.refresh_cuda); row.addWidget(self.grid_sel); row.addStretch(); v.addLayout(row)
        self.cuda_plot=Plot("Execution time across implementations","Lower is faster · milliseconds")
        v.addWidget(self.cuda_plot,1)
        self.cuda_table=self.table(["Model","CPU ms","GPU ms","Tiled ms","Halo ms","Halo speedup","Halo GB/s"]); v.addWidget(self.cuda_table)
        return w

    def stream_page(self):
        w,v=self.shell("CUDA streams analysis","Recorded stream-count benchmark from results/cuda_streams_MODEL_V5.csv. Compare 1, 2, 4 and 8 streams for each grid.")
        self.stream_plot=Plot("V5 runtime by CUDA stream count","Milliseconds · supplied CSV")
        v.addWidget(self.stream_plot,1)
        self.stream_table=self.table(["Grid","1 stream ms","2 streams ms","4 streams ms","8 streams ms"]); v.addWidget(self.stream_table)
        return w

    def ai_page(self):
        w,v=self.shell("Physics–AI evaluation","Residual learning, five-seed evaluation, physics comparison and end-to-end runtime metrics from ai/results.")
        split=QSplitter(Qt.Horizontal); self.ai_plot=Plot("Base MLP vs Residual MLP","Five-seed mean ± standard deviation")
        self.ai_runtime=Plot("End-to-end runtime","200 test cases · supplied benchmark")
        split.addWidget(self.ai_plot); split.addWidget(self.ai_runtime); v.addWidget(split,1)
        self.ai_table=self.table(["Method / model","Metric","Mean / result","Std / runtime"]); v.addWidget(self.ai_table)
        self.ai_note=QLabel(""); self.ai_note.setObjectName("muted"); v.addWidget(self.ai_note)
        return w

    def nasa_page(self):
        w,v=self.shell("NASA dataset validation","Transparent view of the repository's NASA comparison artifacts. The source CSVs are shown as supplied; discrepancies are not hidden.")
        self.nasa_metrics=QGridLayout(); self.nasa_cards=[]
        for i,title in enumerate(["NASA validation summary rows","V1–V4 within NASA range","NASA temperature range","V1–V4 center error"]):
            c=Metric(title); self.nasa_cards.append(c); self.nasa_metrics.addWidget(c,0,i)
        v.addLayout(self.nasa_metrics)
        self.nasa_plot=Plot("Model centre temperature vs NASA range","V1–V4 · 2048 grid · °C")
        v.addWidget(self.nasa_plot,1)
        self.nasa_table=self.table(["Model","Model centre °C","NASA min °C","NASA max °C","Centre abs error °C","Within range"]); v.addWidget(self.nasa_table)
        return w

    def twin_page(self):
        w,v=self.shell("Digital Twin execution","Run the repository's documented command-line modes. These are the same six menu options described in README.md.")
        card=QFrame(); card.setObjectName("panel"); cl=QVBoxLayout(card); cl.setContentsMargins(16,14,16,14)
        for title,desc in [
            ("1 · Normal V1–V5 execution","Standard battery thermal simulations and configured GPU benchmarks."),
            ("2 · Automatic validity-aware routing","Hybrid AI within configured validity conditions; V5 CUDA physics fallback otherwise."),
            ("3 · Physics / Base AI / Hybrid comparison","Compares V5 physics, Base AI and Hybrid AI predictions."),
            ("4 · Stateful closed-loop test","Exercises stateful execution and automatic switching."),
            ("5 · Run all Digital Twin tests","Executes the configured Digital Twin test suite."),
            ("6 · V5 GPU performance benchmark","Runs SOC/SOH-aware V5 solver benchmark.")
        ]:
            a=QLabel(title); a.setObjectName("scenarioTitle"); cl.addWidget(a)
            d=QLabel(desc); d.setObjectName("muted"); d.setWordWrap(True); cl.addWidget(d)
        v.addWidget(card)
        row=QHBoxLayout()
        for opt in ["2","3","4","5","6"]:
            b=QPushButton("Run option "+opt); b.setObjectName("primary" if opt=="5" else "secondary")
            b.clicked.connect(lambda _,x=opt:self.launch(x)); row.addWidget(b)
        v.addLayout(row)
        n=QLabel("Live execution requires a compatible NVIDIA GPU, CUDA Toolkit and host compiler. Your Intel HD Graphics 520 laptop can still browse and present recorded results."); n.setWordWrap(True); n.setObjectName("muted"); v.addWidget(n)
        return w

    def console_page(self):
        w,v=self.shell("Build & console","Compile and launch the original CUDA executable on a CUDA-capable machine. On this Intel-only laptop, use the result-view pages or execute on Colab.")
        row=QGridLayout(); row.addWidget(QLabel("Runtime option"),0,0)
        self.mode=QComboBox()
        for label,opt in [("Normal V1–V5","1"),("Automatic validity-aware routing","2"),("Physics / Base AI / Hybrid comparison","3"),("Stateful closed-loop","4"),("All Digital Twin tests","5"),("V5 GPU benchmark","6")]:
            self.mode.addItem(label,opt)
        row.addWidget(self.mode,0,1,1,2)
        self.build_btn=QPushButton("Compile CUDA"); self.build_btn.setObjectName("secondary"); self.build_btn.clicked.connect(self.compile); row.addWidget(self.build_btn,1,0)
        run=QPushButton("Run selected option"); run.setObjectName("primary"); run.clicked.connect(lambda:self.launch(self.mode.currentData())); row.addWidget(run,1,1)
        clear=QPushButton("Clear"); clear.setObjectName("secondary"); clear.clicked.connect(lambda:self.console.clear()); row.addWidget(clear,1,2)
        v.addLayout(row); self.progress=QProgressBar(); self.progress.setTextVisible(False); self.progress.setRange(0,1); v.addWidget(self.progress)
        self.console=QPlainTextEdit(); self.console.setObjectName("console"); self.console.setReadOnly(True); v.addWidget(self.console,1)
        return w

    def plot_bar(self, plot, labels, series, ylabel, log=False):
        fig=plot.fig; fig.clear(); ax=fig.add_subplot(111)
        if not labels:
            ax.text(.5,.5,"No matching CSV data found",ha="center",va="center",transform=ax.transAxes)
        else:
            x=np.arange(len(labels)); n=len(series); width=.78/max(1,n)
            for i,(name,vals) in enumerate(series):
                ax.bar(x+(i-(n-1)/2)*width,vals,width,label=name)
            ax.set_xticks(x,labels); ax.set_ylabel(ylabel); ax.grid(axis="y",alpha=.22)
            if log: ax.set_yscale("log")
            ax.legend(frameon=False,ncol=min(4,n),fontsize=8)
        fig.tight_layout(); plot.canvas.draw()

    def refresh_overview(self):
        v5=rows("results/results_MODEL_V5.csv"); five=rows("ai/results/five_seed_summary.csv")
        r=next((x for x in v5 if x.get("Grid")=="2048"),None)
        if r:
            self.m["speed"].set(fmt(r.get("Halo_Speedup"),2)+"×","Halo vs CPU · 2048²")
            self.m["time"].set(fmt(r.get("Halo(ms)"),3)+" ms","Recorded Halo runtime")
            self.m["bw"].set(fmt(r.get("Halo_BW(GB/s)"),2)+" GB/s","Recorded effective bandwidth")
        rr=next((x for x in five if x.get("Model")=="Residual MLP" and x.get("Metric")=="RMSE_C"),None)
        if rr: self.m["rmse"].set(fmt(rr.get("Mean"),5)+" °C","Five-seed mean")
        models=[f"V{i}" for i in range(1,6)]; series=[(name,[]) for name in ["CPU","GPU","Tiled","Halo"]]
        for model in models:
            data=rows(f"results/results_MODEL_{model}.csv"); rec=next((x for x in data if x.get("Grid")=="2048"),None)
            for j,key in enumerate(["CPU(ms)","GPU(ms)","Tiled(ms)","Halo(ms)"]):
                series[j][1].append(fnum(rec.get(key)) if rec else np.nan)
        self.plot_bar(self.ov_perf,models,series,"Execution time (ms)",True)
        chosen=[x for x in five if x.get("Metric")=="RMSE_C" and x.get("Model") in ("Base MLP","Residual MLP")]
        self.plot_bar(self.ov_ai,[x["Model"] for x in chosen],[("RMSE mean",[fnum(x["Mean"]) for x in chosen])],"RMSE (°C)")
        if chosen:
            ax=self.ov_ai.fig.axes[0]
            ax.clear(); means=[fnum(x["Mean"]) for x in chosen]; std=[fnum(x["Std"]) for x in chosen]
            ax.bar([x["Model"] for x in chosen],means,yerr=std,capsize=5); ax.set_ylabel("RMSE (°C)"); ax.grid(axis="y",alpha=.2); self.ov_ai.fig.tight_layout(); self.ov_ai.canvas.draw()

    def refresh_thermal(self):
        p=ROOT/"results/thermal_map.csv"; fig=self.heat.fig; fig.clear(); ax=fig.add_subplot(111)
        try:
            a=np.loadtxt(p,delimiter=",")
            if a.ndim!=2: raise ValueError("Expected a 2D numeric field")
            im=ax.imshow(a,origin="lower",cmap="inferno",aspect="auto"); fig.colorbar(im,ax=ax,label="Stored field value")
            ax.set_xlabel("X index"); ax.set_ylabel("Y index")
            self.heat_meta.setText(f"{a.shape[0]} × {a.shape[1]} · min {a.min():.5g} · max {a.max():.5g} · mean {a.mean():.5g}")
        except Exception as e:
            ax.text(.5,.5,f"Thermal map unavailable: {e}",ha="center",va="center",transform=ax.transAxes); self.heat_meta.setText("Check results/thermal_map.csv")
        fig.tight_layout(); self.heat.canvas.draw()

    def refresh_cuda(self):
        if not hasattr(self,"cuda_plot"): return
        grid=self.grid_sel.currentText(); labels=[]; series=[(k,[]) for k in ["CPU","GPU","Tiled","Halo"]]; table=[]
        for i in range(1,6):
            model=f"V{i}"; data=rows(f"results/results_MODEL_{model}.csv"); r=next((x for x in data if x.get("Grid")==grid),None)
            if r:
                labels.append(model)
                for j,k in enumerate(["CPU(ms)","GPU(ms)","Tiled(ms)","Halo(ms)"]): series[j][1].append(fnum(r.get(k)))
                table.append([model,*[fmt(r.get(k),4) for k in ["CPU(ms)","GPU(ms)","Tiled(ms)","Halo(ms)","Halo_Speedup","Halo_BW(GB/s)"]]])
        self.plot_bar(self.cuda_plot,labels,series,"Execution time (ms)",True); self.add_table_rows(self.cuda_table,table)

    def refresh_stream(self):
        if not hasattr(self,"stream_plot"): return
        data=rows("results/cuda_streams_MODEL_V5.csv")
        labels=[x.get("Grid","") for x in data]
        series=[(f"{n} streams",[fnum(x.get(f"Streams_{n}")) for x in data]) for n in [1,2,4,8]]
        self.plot_bar(self.stream_plot,labels,series,"Execution time (ms)",True)
        self.add_table_rows(self.stream_table,[[x.get("Grid",""),*[fmt(x.get(f"Streams_{n}"),4) for n in [1,2,4,8]]] for x in data])

    def refresh_ai(self):
        if not hasattr(self,"ai_plot"): return
        summary=rows("ai/results/five_seed_summary.csv"); end=rows("ai/results/final_end_to_end_benchmark.csv")
        chosen=[x for x in summary if x.get("Metric")=="RMSE_C" and x.get("Model") in ("Base MLP","Residual MLP")]
        fig=self.ai_plot.fig; fig.clear(); ax=fig.add_subplot(111)
        if chosen:
            ax.bar([x["Model"] for x in chosen],[fnum(x["Mean"]) for x in chosen],yerr=[fnum(x["Std"]) for x in chosen],capsize=5)
            ax.set_ylabel("RMSE (°C)"); ax.grid(axis="y",alpha=.2)
        else: ax.text(.5,.5,"Five-seed CSV not found",ha="center",va="center",transform=ax.transAxes)
        fig.tight_layout(); self.ai_plot.canvas.draw()
        self.plot_bar(self.ai_runtime,[x.get("method","") for x in end],[("Runtime ms",[fnum(x.get("total_runtime_ms")) for x in end])],"Total runtime (ms)",True)
        data=[[x.get("Model",""),x.get("Metric",""),fmt(x.get("Mean"),6),fmt(x.get("Std"),6)] for x in summary]
        data += [[x.get("method",""),"End-to-end · 200 cases",f"RMSE {x.get('RMSE_C','')} / MAE {x.get('MAE_C','')} / R² {x.get('R2','')}",x.get("total_runtime_ms","")+" ms"] for x in end]
        self.add_table_rows(self.ai_table,data)
        self.ai_note.setText("AI comparison metrics are scalar maximum-temperature prediction metrics. Do not interpret them as spatial heatmap predictions.")

    def refresh_nasa(self):
        if not hasattr(self,"nasa_plot"): return
        raw=rows("results/NASA_validation_summary.csv")
        data=rows("results/validation_summary_V1_V4.csv")
        within=sum(1 for x in data if x.get("Center_Within_NASA_Range","").lower()=="true")
        self.nasa_cards[0].set(str(len(raw)),"Rows in NASA_validation_summary.csv")
        self.nasa_cards[1].set(f"{within}/{len(data)}","V1–V4 cases within NASA range")
        if data:
            self.nasa_cards[2].set(f"{fmt(data[0].get('NASA_Min_C'))}–{fmt(data[0].get('NASA_Max_C'))} °C","NASA range in V1–V4 summary")
            self.nasa_cards[3].set(fmt(max(fnum(x.get("Center_Abs_Error_C")) for x in data))+" °C","Largest centre absolute error")
        labels=[x.get("Model","") for x in data]
        fig=self.nasa_plot.fig; fig.clear(); ax=fig.add_subplot(111)
        if data:
            ax.bar(labels,[fnum(x.get("Model_Tcenter_C")) for x in data],label="Model centre")
            ax.axhspan(fnum(data[0].get("NASA_Min_C")),fnum(data[0].get("NASA_Max_C")),alpha=.22,label="NASA min–max range")
            ax.set_ylabel("Temperature (°C)"); ax.legend(frameon=False); ax.grid(axis="y",alpha=.2)
        else: ax.text(.5,.5,"No V1–V4 NASA comparison rows found",ha="center",va="center",transform=ax.transAxes)
        fig.tight_layout(); self.nasa_plot.canvas.draw()
        self.add_table_rows(self.nasa_table,[[x.get("Model",""),fmt(x.get("Model_Tcenter_C")),fmt(x.get("NASA_Min_C")),fmt(x.get("NASA_Max_C")),fmt(x.get("Center_Abs_Error_C")),x.get("Center_Within_NASA_Range","")] for x in data])

    def refresh_all(self):
        if hasattr(self,"m"): self.refresh_overview()
        if hasattr(self,"heat"): self.refresh_thermal()
        if hasattr(self,"cuda_plot"): self.refresh_cuda()
        if hasattr(self,"stream_plot"): self.refresh_stream()
        if hasattr(self,"ai_plot"): self.refresh_ai()
        if hasattr(self,"nasa_plot"): self.refresh_nasa()
        self.refresh_gpu()

    def refresh_gpu(self):
        nvcc=shutil.which("nvcc"); smi=shutil.which("nvidia-smi")
        gpu="NVIDIA GPU query unavailable"
        if smi:
            try:
                q=subprocess.run([smi,"--query-gpu=name","--format=csv,noheader"],capture_output=True,text=True,timeout=3)
                if q.returncode==0 and q.stdout.strip(): gpu=q.stdout.strip().splitlines()[0]
            except Exception: pass
        self.gpu.setText(f"CUDA compiler: {'found' if nvcc else 'not found'}\n{gpu}")

    def append(self,s):
        self.console.moveCursor(self.console.textCursor().End); self.console.insertPlainText(s); self.console.ensureCursorVisible()
    def stdout(self): self.append(bytes(self.proc.readAllStandardOutput()).decode(errors="replace"))
    def stderr(self): self.append(bytes(self.proc.readAllStandardError()).decode(errors="replace"))
    def busy(self,on,label):
        self.build_btn.setEnabled(not on); self.mode.setEnabled(not on); self.progress.setRange(0,0 if on else 1); self.state.setText(label if on else "RESULTS VIEW")
    def compile(self):
        nvcc=shutil.which("nvcc")
        if not nvcc:
            QMessageBox.warning(self,"CUDA compiler not found","nvcc is not on PATH. This laptop reports Intel HD Graphics 520, which cannot run NVIDIA CUDA kernels. Use Colab or an NVIDIA workstation for compilation; the recorded results remain viewable here.")
            return
        if self.proc.state()!=QProcess.NotRunning: return
        self.console.clear(); self.append("$ nvcc build from repository README\\n")
        sources=[str(p.relative_to(ROOT)) for folder in ("src","kernels") for p in sorted((ROOT/folder).glob("*.cu"))]
        if not sources:
            QMessageBox.warning(self,"CUDA sources not found","Expected .cu files under src/ and kernels/.")
            return
        args=["-rdc=true","-Wno-deprecated-gpu-targets","-DHEAT_MODE=DYNAMIC_Q_MODE","-DEXEC_MODE=NORMAL_EXECUTION","-Iinclude",*sources,"-o","thermal.exe" if os.name=="nt" else "thermal"]
        self.action="build"; self.busy(True,"BUILDING")
        self.proc.start(nvcc,args)
    def launch(self,opt):
        exe=ROOT/("thermal.exe" if os.name=="nt" else "thermal")
        if not exe.exists():
            QMessageBox.warning(self,"Executable not found","Compile the CUDA executable on a CUDA-capable NVIDIA machine first. You can still use all result visualization pages.")
            return
        if self.proc.state()!=QProcess.NotRunning: return
        self.console.clear(); self.append(f"$ {exe.name} {opt}\\n")
        self.action="run"; self.busy(True,"EXECUTING"); self.proc.start(str(exe),[str(opt)])
        self.goto(7)
    def finished(self,code,status):
        self.busy(False,"COMPLETED" if code==0 else "PROCESS ERROR"); self.append(f"\\n[Process finished · exit code {code}]\\n"); self.refresh_all()
    def proc_error(self,e):
        self.append("\\n[Process error: "+self.proc.errorString()+"]\\n"); self.busy(False,"ERROR")

STYLE="""
QMainWindow,QWidget{background:#f3f6f9;color:#203448;font-family:'Segoe UI',Arial;font-size:10pt}
QLabel{background:transparent}
#sidebar{background:#142b40;border-right:1px solid #25445b}
#brandCard{background:#1b3b53;border:1px solid #31566e;border-radius:10px}
#brand{background:transparent;color:#ffffff;font-size:16pt;font-weight:900;letter-spacing:1.1px;padding:0}
#brandSub{background:transparent;color:#78d7cc;font-size:8pt;font-weight:800;letter-spacing:1px;padding:0}
#sideNote{background:transparent;color:#b7c8d5;font-size:8pt;padding:5px 2px}
#gpu{background:#1d4053;color:#d4f2eb;border:1px solid #31586a;border-radius:8px;padding:10px;font-size:8pt}
#nav{background:transparent;color:#d5e0e8;border:0;text-align:left;padding:11px 12px;border-radius:7px;font-weight:650;min-height:20px}
#nav:checked{background:#087f79;color:white}
#nav:hover{background:#24445a;color:white}
#top{background:white;border-bottom:1px solid #e1e8ee}
#topTitle{background:transparent;font-size:11pt;font-weight:750;color:#1c354a}
#status{background:#e6f5f1;color:#087c70;padding:7px 11px;border-radius:10px;font-size:8pt;font-weight:800}
#pageTitle{font-size:22pt;font-weight:800;color:#17334b}
#pageDesc,#muted{color:#718496;font-size:9pt}
#panel,#metric,#notice{background:white;border:1px solid #e0e8ee;border-radius:9px}
#panelTitle{font-size:11pt;font-weight:750;color:#213b52}
#metricLabel{color:#718496;font-size:8pt;font-weight:700}
#metricValue{font-size:22pt;font-weight:800;color:#17354e}
#notice{padding:10px}
#noticeText{color:#8a5a26;font-size:9pt}
#scenarioTitle{font-weight:700;color:#26445b}
QPushButton{padding:9px 12px;border-radius:6px;font-weight:700}
#primary{background:#087f79;color:white;border:1px solid #087f79}
#secondary{background:white;color:#36546c;border:1px solid #d5e0e8}
QComboBox{background:white;border:1px solid #d5e0e8;border-radius:5px;padding:7px}
QTableWidget{background:white;border:1px solid #e0e8ee;gridline-color:#edf1f4}
QHeaderView::section{background:#edf3f6;color:#52697d;padding:7px;border:0;font-weight:700}
QPlainTextEdit#console{background:#101d29;color:#c5e1d9;border:1px solid #233b4c;border-radius:7px;font-family:Consolas,monospace;padding:8px}
QProgressBar{border:0;background:#e4edf1;max-height:5px}
QProgressBar::chunk{background:#0b988d}
"""

def main():
    app=QApplication(sys.argv); app.setFont(QFont("Segoe UI",10))
    w=Window(); w.showMaximized(); sys.exit(app.exec())
if __name__=="__main__": main()
