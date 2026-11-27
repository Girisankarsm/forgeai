import { useRef, useState } from "react";

export interface DroppedFile {
  file: File;
  id: string;
}

export interface DropzoneProps {
  onFiles: (files: DroppedFile[]) => void;
  accept?: string[];
  maxSizeMB?: number;
  error?: string;
}

function fileId(f: File) {
  return `${f.name}-${f.size}-${f.lastModified}`;
}

export default function Dropzone({
  onFiles,
  accept = [".pdf", ".csv", ".docx", ".txt", ".md"],
  maxSizeMB = 50,
  error,
}: DropzoneProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const process = (fileList: FileList | null) => {
    if (!fileList) return;
    const dropped: DroppedFile[] = Array.from(fileList).map((f) => ({
      file: f,
      id: fileId(f),
    }));
    onFiles(dropped);
  };

  return (
    <div>
      {/* File input is a sibling (not a child) of the drop zone to avoid nested-interactive a11y violation */}
      <input
        ref={inputRef}
        type="file"
        multiple
        accept={accept.join(",")}
        className="sr-only"
        aria-label="File input"
        aria-invalid={!!error}
        onChange={(e) => process(e.target.files)}
      />
      <div
        role="button"
        tabIndex={0}
        aria-label="Drop zone: drag and drop documents here, or press Enter to browse"
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          process(e.dataTransfer.files);
        }}
        onClick={() => inputRef.current?.click()}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") inputRef.current?.click();
        }}
        className="flex flex-col items-center justify-center gap-4 p-8 border-2 border-ink cursor-pointer transition-colors duration-fast"
        style={{
          backgroundColor: dragging ? "var(--surface)" : undefined,
          background: `repeating-linear-gradient(45deg, #F1EFE8, #F1EFE8 5px, #E7E4DA 5px, #E7E4DA 10px)`,
        }}
        aria-describedby={error ? "dropzone-error" : undefined}
      >
        <span className="font-mono text-11 uppercase tracking-widest text-ink-soft">
          Drop documents here or{" "}
          <span style={{ color: "var(--ember-text)" }}>browse</span>
        </span>
        <span className="font-mono text-11 text-ink-soft">
          {accept.join(", ")} · max {maxSizeMB}MB each
        </span>
      </div>
      {error && (
        <p id="dropzone-error" role="alert" className="font-mono text-11 mt-2" style={{ color: "var(--ember-text)" }}>
          {error}
        </p>
      )}
    </div>
  );
}
