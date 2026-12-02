import { Card, CardContent } from "@/components/ui/card";
import { Check, CheckCircle2, Loader2, XCircle } from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";

// Shows REAL progress from the backend job (GET /forecast/status/{job_id}):
// stage states and per-model states. Nothing here is timed or simulated.
export default function StatusTracker({ job, results }) {
  // Fallback when no job is available but a finished result is (e.g. reloaded page).
  const fromResults = !job && !!results;
  const stages = job?.stages ?? (fromResults
    ? { preprocessing: "done", training: "done", selection: "done", forecast: "done" }
    : { preprocessing: "pending", training: "pending", selection: "pending", forecast: "pending" });
  const models = job?.models ?? (fromResults
    ? Object.fromEntries((results.all_models || []).map((m) => [m.model_name, m.status]))
    : {});
  const modelNames = Object.keys(models);
  const failed = job?.state === "error";
  const succeeded = job?.state === "success" || fromResults;

  const finished = (st) => st === "success" || st === "failed" || st === "timeout";
  const modelsDone = modelNames.length > 0 && modelNames.every((m) => finished(models[m]));
  const doneCount = modelNames.filter((m) => finished(models[m])).length;

  const statusText = failed
    ? "Failed"
    : succeeded
    ? "Completed"
    : modelNames.length && !modelsDone
    ? `Training models (${doneCount}/${modelNames.length})`
    : stages.selection === "running"
    ? "Selecting best model"
    : stages.forecast === "running"
    ? "Generating forecast"
    : stages.preprocessing === "running"
    ? "Preprocessing data"
    : "Starting";

  return (
    <Card className="shadow-sm border border-slate-200 overflow-hidden">
      <div className="px-7 pt-6 pb-5 border-b border-slate-100 bg-white">
        <p className="text-xs font-bold uppercase tracking-widest text-slate-400">Status</p>
        <p className="mt-1 text-sm font-semibold text-slate-900">Forecast Progress</p>
      </div>

      <CardContent className="px-7 py-6 space-y-4 bg-white">
        <StepIndicator label="Upload Complete" completed icon={<Check className="h-4 w-4" />} />

        <StepIndicator
          label="Preprocessing Data"
          completed={stages.preprocessing === "done"}
          failed={stages.preprocessing === "failed"}
          running={stages.preprocessing === "running"}
          icon={stageIcon(stages.preprocessing, "2")}
        />

        <div className={stages.preprocessing === "pending" ? "opacity-50" : ""}>
          <StepIndicator
            label="Training Models"
            completed={stages.training === "done"}
            failed={stages.training === "failed"}
            running={stages.training === "running"}
            icon={stageIcon(stages.training, "3")}
            showSubSteps
          >
            <div className="mt-3 space-y-2 pl-7">
              {modelNames.map((m) => (
                <ModelTrainingRow key={m} model={m} state={models[m]} />
              ))}
            </div>
          </StepIndicator>
        </div>

        <StepIndicator
          label="Selecting Best Model"
          completed={stages.selection === "done"}
          failed={stages.selection === "failed"}
          running={stages.selection === "running"}
          icon={stageIcon(stages.selection, "4")}
        />

        <StepIndicator
          label="Generating Forecast"
          completed={stages.forecast === "done"}
          failed={stages.forecast === "failed"}
          running={stages.forecast === "running"}
          icon={stageIcon(stages.forecast, "5")}
        />

        {failed && (
          <Alert className="mt-6 border-red-200 bg-red-50 shadow-sm">
            <XCircle className="h-4 w-4 text-red-600 mt-1" />
            <AlertTitle className="text-red-900 font-bold">Forecast Failed</AlertTitle>
            <AlertDescription className="text-red-800 break-words">
              {job.error || "An unknown error occurred."}
            </AlertDescription>
          </Alert>
        )}

        {succeeded && (
          <Alert className="mt-6 border-green-200 bg-green-50 shadow-sm">
            <CheckCircle2 className="h-4 w-4 text-green-600 mt-1" />
            <AlertTitle className="text-green-900 font-bold">Forecast Ready</AlertTitle>
            <AlertDescription className="text-green-800">
              All steps completed successfully. Review results below.
            </AlertDescription>
          </Alert>
        )}
      </CardContent>

      <div className="px-7 py-5 border-t border-slate-100 bg-slate-50">
        <p className="text-xs font-medium uppercase text-slate-500">Current Status</p>
        <p className="mt-1 text-sm font-medium text-slate-700">{statusText}</p>
      </div>
    </Card>
  );
}

function stageIcon(state, number) {
  if (state === "done") return <Check className="h-4 w-4" />;
  if (state === "failed") return <XCircle className="h-4 w-4" />;
  if (state === "running") return <Loader2 className="h-4 w-4 animate-spin" />;
  return number;
}

function StepIndicator({ label, completed, failed, running, icon, showSubSteps, children }) {
  const disabled = !completed && !running && !failed;
  return (
    <div>
      <div className="flex items-start gap-3">
        <div
          className={`mt-0.5 flex h-7 w-7 flex-shrink-0 items-center justify-center rounded-full border-2 font-semibold transition-all ${
            completed
              ? "border-green-500 bg-green-500 text-white"
              : failed
              ? "border-red-500 bg-red-500 text-white"
              : disabled
              ? "border-slate-300 bg-slate-100 text-slate-400"
              : "border-blue-500 bg-blue-50 text-blue-600"
          }`}
        >
          {icon}
        </div>
        <div className="flex-1">
          <p
            className={`text-sm font-medium transition-all ${
              completed
                ? "text-green-700"
                : failed
                ? "text-red-700"
                : disabled
                ? "text-slate-400"
                : "text-slate-900"
            }`}
          >
            {label}
          </p>
          {completed && <p className="mt-0.5 text-xs font-medium text-green-600">Completed</p>}
          {failed && <p className="mt-0.5 text-xs font-medium text-red-600">Failed</p>}
        </div>
      </div>
      {showSubSteps && children}
    </div>
  );
}

function ModelTrainingRow({ model, state }) {
  const isDone = state === "success";
  const isBad = state === "failed" || state === "timeout";
  return (
    <div className="flex items-center gap-2">
      <div
        className={`h-1.5 w-1.5 rounded-full transition-all ${
          isDone ? "bg-green-500" : isBad ? "bg-red-500" : "bg-slate-300"
        }`}
      />
      <span
        className={`text-xs font-medium transition-all ${
          isDone ? "text-green-700" : isBad ? "text-red-700" : "text-slate-600"
        }`}
      >
        {model}
      </span>
      <span className="ml-auto flex items-center gap-1 text-[10px] font-medium uppercase">
        {isDone && <Check className="h-3 w-3 text-green-600" />}
        {isBad && (
          <>
            <XCircle className="h-3 w-3 text-red-600" />
            <span className="text-red-600">{state}</span>
          </>
        )}
        {!isDone && !isBad && (state === "running" ? (
          <Loader2 className="h-3 w-3 animate-spin text-blue-400" />
        ) : (
          <span className="text-slate-400">queued</span>
        ))}
      </span>
    </div>
  );
}
