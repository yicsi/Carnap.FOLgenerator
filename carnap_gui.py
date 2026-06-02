from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

from main import ProofFailure, Solver, counterexample, rendered_proof, split_problem


DEFAULT_PROBLEM = "Ex(A(x) \\/ B(x)) |- ExA(x) \\/ ExB(x)"


class CarnapSolverApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Carnap FOL Proof Generator")
        self.geometry("980x720")
        self.minsize(820, 560)

        self.ascii_var = tk.BooleanVar(value=True)
        self.depth_var = tk.IntVar(value=9)

        self._build_ui()
        self._insert_default()

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)

        header = ttk.Frame(self, padding=(12, 10, 12, 4))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)

        title = ttk.Label(header, text="Carnap FOL Proof Generator", font=("Segoe UI", 16, "bold"))
        title.grid(row=0, column=0, sticky="w")

        controls = ttk.Frame(header)
        controls.grid(row=0, column=1, sticky="e")
        ttk.Checkbutton(controls, text="ASCII formulas", variable=self.ascii_var).grid(row=0, column=0, padx=(0, 12))
        ttk.Label(controls, text="Max depth").grid(row=0, column=1, padx=(0, 6))
        ttk.Spinbox(controls, from_=3, to=20, width=4, textvariable=self.depth_var).grid(row=0, column=2)

        input_frame = ttk.LabelFrame(self, text="Input sequent", padding=10)
        input_frame.grid(row=1, column=0, sticky="ew", padx=12, pady=(6, 8))
        input_frame.columnconfigure(0, weight=1)
        self.input_text = tk.Text(input_frame, height=3, wrap="word", font=("Consolas", 12), undo=True)
        self.input_text.grid(row=0, column=0, sticky="ew")

        button_frame = ttk.Frame(self, padding=(12, 0, 12, 8))
        button_frame.grid(row=2, column=0, sticky="ew")
        ttk.Button(button_frame, text="Generate", command=self.generate).grid(row=0, column=0, padx=(0, 8))
        ttk.Button(button_frame, text="Copy Proof", command=lambda: self.copy_text(self.proof_text)).grid(row=0, column=1, padx=(0, 8))
        ttk.Button(button_frame, text="Copy Guide", command=lambda: self.copy_text(self.guide_text)).grid(row=0, column=2, padx=(0, 8))
        ttk.Button(button_frame, text="Clear", command=self.clear).grid(row=0, column=3)

        output = ttk.PanedWindow(self, orient="horizontal")
        output.grid(row=3, column=0, sticky="nsew", padx=12, pady=(0, 12))

        proof_frame = ttk.LabelFrame(output, text="Copy to Carnap", padding=8)
        guide_frame = ttk.LabelFrame(output, text="Indent / AS guide", padding=8)
        output.add(proof_frame, weight=3)
        output.add(guide_frame, weight=2)

        proof_frame.columnconfigure(0, weight=1)
        proof_frame.rowconfigure(0, weight=1)
        guide_frame.columnconfigure(0, weight=1)
        guide_frame.rowconfigure(0, weight=1)

        self.proof_text = tk.Text(proof_frame, wrap="none", font=("Consolas", 11), undo=True)
        self.proof_text.grid(row=0, column=0, sticky="nsew")
        self._add_scrollbars(proof_frame, self.proof_text)

        self.guide_text = tk.Text(guide_frame, wrap="none", font=("Consolas", 11), undo=True)
        self.guide_text.grid(row=0, column=0, sticky="nsew")
        self._add_scrollbars(guide_frame, self.guide_text)

        status_frame = ttk.Frame(self, padding=(12, 0, 12, 10))
        status_frame.grid(row=4, column=0, sticky="ew")
        status_frame.columnconfigure(0, weight=1)
        self.status = ttk.Label(status_frame, text="Ready")
        self.status.grid(row=0, column=0, sticky="w")

    def _add_scrollbars(self, parent: ttk.Frame, text: tk.Text) -> None:
        y_scroll = ttk.Scrollbar(parent, orient="vertical", command=text.yview)
        x_scroll = ttk.Scrollbar(parent, orient="horizontal", command=text.xview)
        text.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")

    def _insert_default(self) -> None:
        self.input_text.insert("1.0", DEFAULT_PROBLEM)

    def generate(self) -> None:
        problem = self.input_text.get("1.0", "end").strip()
        if not problem:
            messagebox.showwarning("Missing input", "Paste a Carnap sequent first.")
            return

        try:
            premises, conclusion = split_problem(problem)
            bad_env = counterexample(premises, conclusion)
            if bad_env is not None:
                counter = ", ".join(f"{name}={value}" for name, value in bad_env.items())
                self.set_output(f"Not valid. Counterexample:\n{counter}", "")
                self.status.configure(text="Not valid")
                return

            lines = Solver(max_depth=self.depth_var.get()).solve(premises, conclusion)
            proof = "\n".join(rendered_proof(lines, ascii_only=self.ascii_var.get(), guide=False))
            guide = "\n".join(rendered_proof(lines, ascii_only=self.ascii_var.get(), guide=True))
            self.set_output(proof, guide)
            self.status.configure(text=f"Generated {len(lines)} proof lines")
        except (ValueError, ProofFailure) as exc:
            self.set_output("", "")
            self.status.configure(text="Could not build proof")
            messagebox.showerror("Proof error", str(exc))

    def set_output(self, proof: str, guide: str) -> None:
        self.proof_text.delete("1.0", "end")
        self.proof_text.insert("1.0", proof)
        self.guide_text.delete("1.0", "end")
        self.guide_text.insert("1.0", guide)

    def copy_text(self, text_widget: tk.Text) -> None:
        text = text_widget.get("1.0", "end").rstrip()
        if not text:
            self.status.configure(text="Nothing to copy")
            return
        self.clipboard_clear()
        self.clipboard_append(text)
        self.status.configure(text="Copied")

    def clear(self) -> None:
        self.input_text.delete("1.0", "end")
        self.set_output("", "")
        self.status.configure(text="Ready")


def main() -> None:
    CarnapSolverApp().mainloop()


if __name__ == "__main__":
    main()
