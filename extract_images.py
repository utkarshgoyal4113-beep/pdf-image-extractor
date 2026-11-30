import csv
import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
import fitz  # PyMuPDF


class PDFGraphicsExtractorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Batch PDF Graphics Extractor (Raster + Vector)")
        self.root.geometry("680x510")
        self.root.resizable(False, False)

        self.input_folder = tk.StringVar()
        self.min_size = tk.IntVar(value=25)
        self.vector_dpi = tk.IntVar(value=300)
        self.skip_duplicates = tk.BooleanVar(value=True)
        self.enable_vector = tk.BooleanVar(value=True)

        # Folder Selection
        frame_top = tk.Frame(root, padx=10, pady=10)
        frame_top.pack(fill=tk.X)

        tk.Label(frame_top, text="PDF Folder:").pack(side=tk.LEFT)
        tk.Entry(frame_top, textvariable=self.input_folder, width=58).pack(side=tk.LEFT, padx=5)
        tk.Button(frame_top, text="Browse", command=self.browse_folder).pack(side=tk.LEFT)

        # Options Row 1
        frame_opts1 = tk.Frame(root, padx=10, pady=3)
        frame_opts1.pack(fill=tk.X)

        tk.Label(frame_opts1, text="Min Size (px/pt):").pack(side=tk.LEFT)
        tk.Spinbox(frame_opts1, from_=5, to=300, textvariable=self.min_size, width=6).pack(side=tk.LEFT, padx=5)

        tk.Label(frame_opts1, text="Vector Crop DPI:").pack(side=tk.LEFT, padx=(15, 0))
        tk.Spinbox(frame_opts1, from_=150, to=600, increment=50, textvariable=self.vector_dpi, width=6).pack(side=tk.LEFT, padx=5)

        # Options Row 2
        frame_opts2 = tk.Frame(root, padx=10, pady=3)
        frame_opts2.pack(fill=tk.X)

        tk.Checkbutton(
            frame_opts2,
            text="Skip duplicate raster objects per PDF",
            variable=self.skip_duplicates,
        ).pack(side=tk.LEFT)

        tk.Checkbutton(
            frame_opts2,
            text="Enable Vector-Region Cropping Fallback",
            variable=self.enable_vector,
        ).pack(side=tk.LEFT, padx=20)

        # Action Button
        self.btn_run = tk.Button(
            root,
            text="Extract All Graphics & Generate CSV",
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

    @staticmethod
    def _is_overlapping_any(rect, existing_rects, threshold=0.5):
        """Prevent vector fallback from re-cropping an already extracted raster image."""
        if rect.is_empty:
            return True
        rect_area = rect.get_area()
        for r in existing_rects:
            inter = rect & r
            if not inter.is_empty and (inter.get_area() / rect_area) >= threshold:
                return True
        return False

    def extract_vector_regions(self, page, min_pt, dpi, existing_raster_rects, pdf_out_dir, page_num):
        """Cluster vector drawings (excluding long table/page borders) and crop them as PNGs."""
        page_w, page_h = page.rect.width, page.rect.height
        raw_drawings = page.get_drawings()
        if not raw_drawings:
            return 0

        # Filter out long straight table borders and full-page frames
        filtered_drawings = []
        for d in raw_drawings:
            r = d["rect"]
            # Skip full-width/full-height table lines or page borders
            if r.width > page_w * 0.65 or r.height > page_h * 0.65:
                continue
            # Skip single long thin rules (horizontal or vertical table dividers)
            if (r.width > 120 and r.height < 3) or (r.height > 120 and r.width < 3):
                continue
            filtered_drawings.append(d)

        if not filtered_drawings:
            return 0

        # Group nearby vector paths into logical graphic bounding boxes
        clusters = page.cluster_drawings(
            drawings=filtered_drawings,
            x_tolerance=6,
            y_tolerance=6,
        )

        vec_count = 0
        for cluster_rect in clusters:
            # Skip tiny speckles or oversized accidental page clusters
            if cluster_rect.width < min_pt or cluster_rect.height < min_pt:
                continue
            if cluster_rect.width > page_w * 0.85 and cluster_rect.height > page_h * 0.85:
                continue
            if self._is_overlapping_any(cluster_rect, existing_raster_rects):
                continue

            # Add slight padding around the cropped graphic
            padded = fitz.Rect(
                max(0, cluster_rect.x0 - 3),
                max(0, cluster_rect.y0 - 3),
                min(page_w, cluster_rect.x1 + 3),
                min(page_h, cluster_rect.y1 + 3),
            )

            pix = page.get_pixmap(clip=padded, dpi=dpi, alpha=False)
            os.makedirs(pdf_out_dir, exist_ok=True)
            vec_count += 1
            img_filename = f"Page_{page_num + 1:03d}_Vec_{vec_count:02d}.png"
            pix.save(os.path.join(pdf_out_dir, img_filename))
            pix = None

        return vec_count

    def process_pdfs(self, folder):
        pdf_files = sorted([f for f in os.listdir(folder) if f.lower().endswith(".pdf")])
        if not pdf_files:
            self.log("No PDF files found in the selected folder.")
            self.btn_run.configure(state="normal")
            return

        output_root = os.path.join(folder, "Extracted_Images")
        os.makedirs(output_root, exist_ok=True)

        min_px = self.min_size.get()
        dpi = self.vector_dpi.get()
        dedup = self.skip_duplicates.get()
        use_vector = self.enable_vector.get()

        csv_rows = []
        grand_raster = 0
        grand_vector = 0

        self.log(f"Found {len(pdf_files)} PDF(s). Starting extraction...\n")

        for pdf_name in pdf_files:
            pdf_path = os.path.join(folder, pdf_name)
            base_name = os.path.splitext(pdf_name)[0]
            pdf_out_dir = os.path.join(output_root, base_name)

            raster_count = 0
            vector_count = 0
            total_pages = 0
            status = "Success"

            try:
                doc = fitz.open(pdf_path)
                total_pages = len(doc)
                seen_xrefs = set()

                for page_num in range(total_pages):
                    page = doc[page_num]
                    page_raster_rects = []

                    # --- METHOD 1: Embedded Raster Images ---
                    images = page.get_images(full=True)
                    for img_idx, img_info in enumerate(images, start=1):
                        xref = img_info[0]
                        smask = img_info[1]

                        # Track bounding boxes on page to avoid vector overlap
                        for r in page.get_image_rects(xref):
                            page_raster_rects.append(r)

                        if dedup and xref in seen_xrefs:
                            continue
                        seen_xrefs.add(xref)

                        pix = fitz.Pixmap(doc, xref)
                        if pix.width < min_px or pix.height < min_px:
                            pix = None
                            continue

                        # Handle transparency masks (SMask) cleanly
                        if smask > 0:
                            mask_pix = fitz.Pixmap(doc, smask)
                            if pix.n - pix.alpha > 3:
                                pix = fitz.Pixmap(fitz.csRGB, pix)
                            pix = fitz.Pixmap(pix, mask_pix)
                            mask_pix = None
                        elif pix.n - pix.alpha > 3:
                            pix = fitz.Pixmap(fitz.csRGB, pix)

                        os.makedirs(pdf_out_dir, exist_ok=True)
                        img_filename = f"Page_{page_num + 1:03d}_Raster_{img_idx:02d}.png"
                        pix.save(os.path.join(pdf_out_dir, img_filename))
                        pix = None
                        raster_count += 1

                    # --- METHOD 2: Vector Graphics Fallback ---
                    if use_vector:
                        vector_count += self.extract_vector_regions(
                            page, min_px, dpi, page_raster_rects, pdf_out_dir, page_num
                        )

                doc.close()
                total_pdf_graphics = raster_count + vector_count
                grand_raster += raster_count
                grand_vector += vector_count

                self.log(
                    f"[OK] {pdf_name} -> Total: {total_pdf_graphics} "
                    f"(Raster: {raster_count}, Vector: {vector_count})"
                )

            except Exception as e:
                status = f"Error: {e}"
                self.log(f"[ERROR] {pdf_name}: {e}")

            csv_rows.append([
                pdf_name,
                total_pages,
                raster_count,
                vector_count,
                raster_count + vector_count,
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
                    "Raster Images",
                    "Vector Graphics",
                    "Total Graphics Exported",
                    "Status",
                ])
                writer.writerows(csv_rows)
                writer.writerow([
                    "TOTAL",
                    sum(r[1] for r in csv_rows),
                    grand_raster,
                    grand_vector,
                    grand_raster + grand_vector,
                    "Completed",
                ])
            self.log(f"\nCSV Report saved: {csv_path}")
        except Exception as e:
            self.log(f"\n[ERROR] Could not write CSV report: {e}")

        total_all = grand_raster + grand_vector
        self.log(f"Done! Total graphics exported: {total_all} (Raster: {grand_raster}, Vector: {grand_vector})")
        self.btn_run.configure(state="normal")
        messagebox.showinfo(
            "Complete",
            f"Extraction finished!\n\n"
            f"Raster Images: {grand_raster}\n"
            f"Vector Graphics: {grand_vector}\n"
            f"Total Exported: {total_all}\n\n"
            f"CSV Report saved inside Extracted_Images.",
        )


if __name__ == "__main__":
    root = tk.Tk()
    app = PDFGraphicsExtractorApp(root)
    root.mainloop()
