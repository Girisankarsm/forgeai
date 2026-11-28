import { Component, ErrorInfo, ReactNode } from "react";
import Button from "./Button";

interface Props {
  children: ReactNode;
  fallbackTitle?: string;
}

interface State {
  hasError: boolean;
  error: Error | null;
}

export default class ErrorBoundary extends Component<Props, State> {
  public state: State = {
    hasError: false,
    error: null,
  };

  public static getDerivedStateFromError(error: Error): State {
    return { hasError: true, error };
  }

  public componentDidCatch(error: Error, errorInfo: ErrorInfo) {
    console.error("ErrorBoundary caught an error:", error, errorInfo);
  }

  public handleReset = () => {
    this.setState({ hasError: false, error: null });
    window.location.reload();
  };

  public render() {
    if (this.state.hasError) {
      return (
        <div className="flex flex-col gap-6 p-8 border-2 border-ink bg-surface shadow-hard max-w-2xl mx-auto my-12">
          <div className="flex items-center gap-3">
            <span className="font-mono font-bold uppercase tracking-widest px-2 py-1 text-11 bg-ember text-ink">
              SYSTEM RECOVERY
            </span>
            <span className="font-mono font-bold text-14 text-ink">
              {this.props.fallbackTitle || "Render Exception Caught"}
            </span>
          </div>
          <p className="font-mono text-14 text-ink-soft">
            A component failed to render. The pipeline state and disk artifacts remain safe.
          </p>
          {this.state.error && (
            <pre className="p-4 border-2 border-ink bg-ink text-paper font-mono text-12 overflow-x-auto whitespace-pre-wrap">
              {this.state.error.message}
            </pre>
          )}
          <div className="flex gap-4 pt-2">
            <Button variant="primary" onClick={this.handleReset}>
              Reload Interface
            </Button>
            <Button variant="secondary" onClick={() => (window.location.href = "/brief")}>
              Return to Brief
            </Button>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}
