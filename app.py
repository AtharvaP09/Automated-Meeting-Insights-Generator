import tkinter as tk
from tkinter import ttk, scrolledtext, filedialog
from ttkthemes import ThemedTk
import threading
import warnings

import analysis_backend

warnings.filterwarnings("ignore")

class MeetingAnalyzerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Meeting Analysis Tool")
        self.root.geometry("950x800")
        
        self.font_tuple = ("Helvetica", 10)
        self.speaker_colors = ["#E1F5FE", "#F1F8E9"]

        self._setup_gui()
        self._load_models_background()

    def _load_models_background(self):
        """Load models in a separate thread to not freeze the GUI."""
        self.status_label.config(text="Loading models, please wait...")
        self.btn_upload.config(state=tk.DISABLED)

        loading_thread = threading.Thread(target=self._load_models_and_enable_gui)
        loading_thread.daemon = True
        loading_thread.start()

    def _load_models_and_enable_gui(self):
        """Target for the loading thread."""
        analysis_backend.load_models()
        self.root.after(0, self._on_models_loaded)

    def _on_models_loaded(self):
        """Called when models are finished loading."""
        self.status_label.config(text="Models loaded. Ready to analyze.")
        self.btn_upload.config(state=tk.NORMAL)

    def _on_treeview_resize(self, event):
        """Dynamically adjusts the 'Transcript' column width on resize."""
        fixed_width = 320 # Sum of Timestamp (120), Speaker (80), Sentiment (120)
        new_transcript_width = event.width - fixed_width
        if new_transcript_width > 100:
            self.upload_treeview.column("transcript", width=new_transcript_width)

    def _on_treeview_select(self, event):
        """Displays the full transcript of the selected row in the details box."""
        selected_item = self.upload_treeview.focus()
        if not selected_item:
            return
        
        item_values = self.upload_treeview.item(selected_item, "values")
        full_transcript = item_values[3]
        
        self.transcript_detail_area.config(state=tk.NORMAL)
        self.transcript_detail_area.delete("1.0", tk.END)
        self.transcript_detail_area.insert(tk.END, full_transcript)
        self.transcript_detail_area.config(state=tk.DISABLED)

    def _setup_gui(self):
        """Creates all the widgets for the application."""
        main_frame = ttk.Frame(self.root, padding=20)
        main_frame.pack(fill=tk.BOTH, expand=True)

        controls_frame = ttk.Frame(main_frame)
        controls_frame.pack(fill=tk.X, pady=5)
        
        self.btn_upload = ttk.Button(controls_frame, text="Upload and Process Audio File", command=self.process_uploaded_file)
        self.btn_upload.pack(side=tk.LEFT, pady=(0, 10))
        
        self.upload_progress_bar = ttk.Progressbar(controls_frame, mode='indeterminate')
        
        summary_frame = ttk.LabelFrame(main_frame, text="Summary", padding=10)
        summary_frame.pack(fill=tk.X, pady=5)
        self.summary_output_area = scrolledtext.ScrolledText(summary_frame, wrap=tk.WORD, height=4, font=self.font_tuple)
        self.summary_output_area.pack(fill=tk.X, expand=True)
        
        tree_frame = ttk.LabelFrame(main_frame, text="Full Transcript", padding=10)
        tree_frame.pack(fill=tk.BOTH, expand=True)

        columns = ("timestamp", "speaker", "sentiment", "transcript")
        self.upload_treeview = ttk.Treeview(tree_frame, columns=columns, show="headings")

        self.upload_treeview.heading("timestamp", text="Timestamp")
        self.upload_treeview.heading("speaker", text="Speaker")
        self.upload_treeview.heading("sentiment", text="Sentiment")
        self.upload_treeview.heading("transcript", text="Transcript")
        
        self.upload_treeview.column("timestamp", width=120, anchor=tk.W, stretch=tk.NO)
        self.upload_treeview.column("speaker", width=80, anchor=tk.W, stretch=tk.NO)
        self.upload_treeview.column("sentiment", width=120, anchor=tk.W, stretch=tk.NO)
        self.upload_treeview.column("transcript", width=500)
        
        scrollbar = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.upload_treeview.yview)
        self.upload_treeview.configure(yscroll=scrollbar.set)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.upload_treeview.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        self.upload_treeview.tag_configure("speaker0_color", background=self.speaker_colors[0])
        self.upload_treeview.tag_configure("speaker1_color", background=self.speaker_colors[1])

        self.upload_treeview.bind('<Configure>', self._on_treeview_resize)
        self.upload_treeview.bind('<<TreeviewSelect>>', self._on_treeview_select)

        detail_frame = ttk.LabelFrame(main_frame, text="Selection Details", padding=10)
        detail_frame.pack(fill=tk.X, pady=5)
        self.transcript_detail_area = scrolledtext.ScrolledText(detail_frame, wrap=tk.WORD, height=3, font=self.font_tuple, state=tk.DISABLED)
        self.transcript_detail_area.pack(fill=tk.X, expand=True)

        self.status_label = ttk.Label(self.root, text="Welcome! Ready to analyze.", padding=5, anchor=tk.W)
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X)

    def process_uploaded_file(self):
        filepath = filedialog.askopenfilename(title="Select an Audio File", filetypes=(("Audio Files", "*.wav *.mp3"), ("All files", "*.*")))
        if not filepath: return
            
        self.summary_output_area.delete('1.0', tk.END)
        self.transcript_detail_area.config(state=tk.NORMAL)
        self.transcript_detail_area.delete('1.0', tk.END)
        self.transcript_detail_area.config(state=tk.DISABLED)
        for i in self.upload_treeview.get_children():
            self.upload_treeview.delete(i)
            
        self.status_label.config(text=f"Selected file: {filepath}")
        self.upload_progress_bar.pack(side=tk.LEFT, padx=10, pady=(0, 10), fill=tk.X, expand=True)
        self.upload_progress_bar.start(10)
        
        analysis_thread = threading.Thread(
            target=analysis_backend.run_analysis_pipeline,
            args=(filepath, lambda data, is_final=False: self.root.after(0, self.update_upload_gui, data, is_final))
        )
        analysis_thread.daemon = True
        analysis_thread.start()

    def update_upload_gui(self, data, is_final=False):
        if is_final:
            self.upload_progress_bar.stop()
            self.upload_progress_bar.pack_forget()
            self.status_label.config(text="Analysis Complete.")
            
            if isinstance(data, str):
                self.summary_output_area.insert(tk.END, "An error occurred.")
                self.upload_treeview.insert("", tk.END, values=("Error", "", "", data))
                return
            
            self.summary_output_area.insert(tk.END, data["summary"])
            
            speaker_map = {}
            for row in data["results"]:
                speaker_id = row["speaker"]
                if speaker_id not in speaker_map:
                    speaker_map[speaker_id] = len(speaker_map) % 2
                
                tag_name = f"speaker{speaker_map[speaker_id]}_color"
                
                self.upload_treeview.insert(
                    "", tk.END, 
                    values=(row["timestamp"], row["speaker"], row["sentiment"], row["text"]),
                    tags=(tag_name,)
                )
        else:
            self.status_label.config(text=data)
        
    def run(self):
        self.root.mainloop()

if __name__ == "__main__":
    root = ThemedTk(theme="Radiance")
    app = MeetingAnalyzerApp(root)
    app.run()