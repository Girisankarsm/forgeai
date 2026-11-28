import { Routes, Route, Navigate } from "react-router-dom";
import Shell from "./Shell";
import Brief from "./pages/Brief";
import Build from "./pages/Build";
import Verdict from "./pages/Verdict";
import Diffs from "./pages/Diffs";
import Talk from "./pages/Talk";
import Archive from "./pages/Archive";
import ErrorBoundary from "./ui/ErrorBoundary";
import { RunProvider } from "./context/RunContext";

export default function App() {
  return (
    <ErrorBoundary>
      <RunProvider>
        <Shell>
          <Routes>
            <Route path="/" element={<Navigate to="/brief" replace />} />
            <Route path="/brief" element={<Brief />} />
            <Route path="/build/:runId?" element={<Build />} />
            <Route path="/verdict/:runId?" element={<Verdict />} />
            <Route path="/diffs/:runId?" element={<Diffs />} />
            <Route path="/talk/:runId?" element={<Talk />} />
            <Route path="/archive" element={<Archive />} />
          </Routes>
        </Shell>
      </RunProvider>
    </ErrorBoundary>
  );
}
