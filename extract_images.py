import csv
import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
import cv2
import fitz  # PyMuPDF
import numpy as np


class PDFConnectorExtractorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Batch PDF Connector Graphic Extractor")
        self.root.geometry("680x510")
        self.root.resizable(False, False)

        self.input_folder = tk.StringVar()
        self.render_dpi = tk.IntVar(value=300)
        self.min_width = tk.IntVar(value=80)
        self.min_height = tk.IntVar(value=40)
        self.skip_omega = tk.BooleanVar(value=True)

        # Folder Selection
        frame_top = tk.Frame(root, padx=10, pady=10)
        frame_top.pack(fill=tk.X)

        tk.Label(frame_top, text="PDF Folder:").pack(side=tk.LEFT)
        tk.Entry(frame_top, textvariable=self.input_folder, width=58).pack(side=tk.LEFT, padx=5)
        tk.Button(frame_top, text="Browse", command=self.browse_folder).pack(side=tk.LEFT)

        # Options Row 1
        frame_opts1 = tk.Frame(root, padx=10, pady=3)
        frame_opts1.pack(fill=tk.X)

        tk.Label(frame_opts1, text="Render DPI:").pack(side=tk.LEFT)
        tk.Spinbox(frame_opts1, from_=150, to=600, increment=50, textvariable=self.render_dpi, width=6).pack(side=tk.LEFT, padx=5)

        tk.Label(frame_opts1, text="Min Width (px):").pack(side=tk.LEFT, padx=(12, 0))
        tk.Spinbox(frame_opts1, from_=20, to=500, increment=10, textvariable=self.min_width, width=6).pack(side=tk.LEFT, padx=5)

        tk.Label(frame_opts1, text="Min Height (px):").pack(side=tk.LEFT, padx=(12, 0))
        tk.Spinbox(frame_opts1, from_=20, to=500, increment=10, textvariable=self.min_height, width=6).pack(side=tk.LEFT, padx=5)

        # Options Row 2
        frame_opts2 = tk.Frame(root, padx=10, pady=3)
        frame_opts2.pack(fill=tk.X)

        tk.Checkbutton(
            frame_opts2,
            text="Skip small square symbols (e.g., Ω / measurement icons)",
            variable=self.skip_omega,
        ).pack(side=tk.LEFT)

        # Action Button
        self.btn_run = tk.Button(
            root,
            text="Extract Complete Graphics & Generate CSV",
            command=self.start_extraction,
            bg="#0078D7",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=20,
            pady=6,
        )
        self.btn_run.pack(pady=10)

        # Log Output
        self.log_box = scrolledtext.ScrolledText(root, height=19, width=82, state="disabled")
        self.log_box.pack(padx=10, pady=5)

    def browse_folder(self):
        folder = filedialog.askdirectory(title="Select Folder Containing PDFs")
        if folder:
            self.input_folder.set(folder)

    def log(self, message):
        self.log_box.configure(state="normal")
        self.log_box.insert(tk.END, message + "\n")
        self.log_box.see(tk.END)
        self.log_box.configure(state="disabled")

    def start_extraction(self):
        folder = self.input_folder.get().strip()
        if not folder or not os.path.isdir(folder):
            messagebox.showerror("Error", "Please select a valid folder containing PDF files.")
            return

        self.btn_run.configure(state="disabled")
        threading.Thread(target=self.process_pdfs, args=(folder,), daemon=True).start()

    def extract_page_graphics(self, page, dpi, min_w, min_h, skip_omega, pdf_out_dir, base_name, page_num):
        """
        Render the full page cleanly, strip text and table borders on a detection mask,
        locate each complete connector graphic, and crop it from the untouched render.
        """
        scale = dpi / 72.0
        pix = page.get_pixmap(dpi=dpi, alpha=False)

        # Convert PyMuPDF Pixmap to OpenCV BGR array (untouched source for final crops)
        img_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        h_img, w_img = img_bgr.shape[:2]

        # Build a grayscale copy strictly for detection
        detect_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # 1. Erase body text (font size >= 6.5 pt) on the detection mask
        #    Tiny pin numbers inside connectors (< 6.5 pt) are left intact.
        text_dict = page.get_text("dict")
        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    if span.get("size", 0) >= 6.5 and span.get("text", "").strip():
                        x0, y0, x1, y1 = span["bbox"]
                        px0 = max(0, int(x0 * scale) - 3)
                        py0 = max(0, int(y0 * scale) - 3)
                        px1 = min(w_img, int(x1 * scale) + 3)
                        py1 = min(h_img, int(y1 * scale) + 3)
                        detect_gray[py0:py1, px0:px1] = 255

        # 2. Binarize (dark ink becomes white foreground = 255)
        _, binary = cv2.threshold(detect_gray, 240, 255, cv2.THRESH_BINARY_INV)

        # 3. Remove long horizontal and vertical table borders
        horiz_len = max(60, int(dpi * 0.55))  # ~165 px at 300 DPI
        vert_len = max(60, int(dpi * 0.55))

        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1))
        vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_len))

        horiz_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horiz_kernel, iterations=1)
        vert_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vert_kernel, iterations=1)

        # Slightly dilate detected table lines so their anti-aliased edges are cleanly removed
        line_mask = cv2.dilate(cv2.bitwise_or(horiz_lines, vert_lines), np.ones((3, 3), np.uint8), iterations=1)
        no_lines = cv2.subtract(binary, line_mask)

        # 4. Merge closely spaced connector pins/outlines into a single solid region
        merge_x = max(12, int(dpi * 0.11))  # ~33 px at 300 DPI
        merge_y = max(8, int(dpi * 0.07))   # ~21 px at 300 DPI
        merge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (merge_x, merge_y))
        merged = cv2.dilate(no_lines, merge_kernel, iterations=1)

        # 5. Find and filter candidate graphic bounding boxes
        contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)

            # Skip tiny noise/speckles
            if w < min_w or h < min_h:
                continue

            # Skip accidental full-page frames
            if w > w_img * 0.90 and h > h_img * 0.90:
                continue

            # Skip small square measurement symbols (like Ω) if enabled
            if skip_omega:
                aspect = w / float(h)
                if 0.65 <= aspect <= 1.45 and w < int(dpi * 0.65) and h < int(dpi * 0.65):
                    continue

            # Verify the region actually contains meaningful graphic ink (not blank noise)
            ink_pixels = cv2.countNonZero(no_lines[y : y + h, x : x + w])
            if ink_pixels < 150:
                continue

            boxes.append((x, y, w, h))

        # Sort top-to-bottom, then left-to-right
        boxes.sort(key=lambda b: (b[1] // 40, b[0]))

        # 6. Crop each complete graphic from the UNTOUCHED 300 DPI render
        saved_count = 0
        pad = max(6, int(dpi * 0.04))  # ~12 px clean margin

        for x, y, w, h in boxes:
            x0 = max(0, x - pad)
            y0 = max(0, y - pad)
            x1 = min(w_img, x + w + pad)
            y1 = min(h_img, y + h + pad)

            crop = img_bgr[y0:y1, x0:x1]
            os.makedirs(pdf_out_dir, exist_ok=True)
            saved_count += 1
            img_filename = f"{base_name}_P{page_num + 1:03d}_{saved_count:02d}.png"
            cv2.imwrite(os.path.join(pdf_out_dir, img_filename), crop)

        return saved_count

    def process_pdfs(self, folder):
        pdf_files = sorted([f for f in os.listdir(folder) if f.lower().endswith(".pdf")])
        if not pdf_files:
            self.log("No PDF files found in the selected folder.")
            self.btn_run.configure(state="normal")
            return

        output_root = os.path.join(folder, "Extracted_Images")
        os.makedirs(output_root, exist_ok=True)

        dpi = self.render_dpi.get()
        min_w = self.min_width.get()
        min_h = self.min_height.get()
        skip_omega = self.skip_omega.get()

        csv_rows = []
        grand_total = 0

        self.log(f"Found {len(pdf_files)} PDF(s). Starting extraction at {dpi} DPI...\n")

        for pdf_name in pdf_files:
            pdf_path = os.path.join(folder, pdf_name)
            base_name = os.path.splitext(pdf_name)[0]
            pdf_out_dir = os.path.join(output_root, base_name)

            pdf_graphic_count = 0
            total_pages = 0
            status = "Success"

            try:
                doc = fitz.open(pdf_path)
                total_pages = len(doc)

                for page_num in range(total_pages):
                    page = doc[page_num]
                    pdf_graphic_count += self.extract_page_graphics(
                        page, dpi, min_w, min_h, skip_omega, pdf_out_dir, base_name, page_num
                    )

                doc.close()
                grand_total += pdf_graphic_count
                self.log(f"[OK] {pdf_name} -> {pdf_graphic_count} complete graphic(s) exported")

            except Exception as e:
                status = f"Error: {e}"
                self.log(f"[ERROR] {pdf_name}: {e}")

            csv_rows.append([
                pdf_name,
                total_pages,
                pdf_graphic_count,
                status,
            ])

        # Write CSV Audit Report
        csv_path = os.path.join(output_root, "Extraction_Report.csv")
        try:
            with open(csv_path, mode="w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "PDF File Name",
                    "Total Pages",
                    "Total Graphics Exported",
                    "Status",
                ])
                writer.writerows(csv_rows)
                writer.writerow([
                    "TOTAL",
                    sum(r[1] for r in csv_rows),
                    grand_total,
                    "Completed",
                ])
            self.log(f"\nCSV Report saved: {csv_path}")
        except Exception as e:
            self.log(f"\n[ERROR] Could not write CSV report: {e}")

        self.log(f"Done! Total complete graphics exported: {grand_total}")
        self.btn_run.configure(state="normal")
        messagebox.showinfo(
            "Complete",
            f"Extraction finished!\n\n"
            f"Total Complete Graphics Exported: {grand_total}\n"
            f"CSV Report saved inside Extracted_Images.",
        )


if __name__ == "__main__":
    root = tk.Tk()
    app = PDFConnectorExtractorApp(root)
    root.mainloop()
