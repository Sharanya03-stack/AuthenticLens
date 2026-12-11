import React, { useCallback, useEffect, useState } from 'react';
import {
  deleteAnalysisResult,
  fetchAnalysisResult,
  fetchHealth,
  fetchHistory,
} from './api/client';
import type {
  AnalysisReport,
  DashboardStats,
  HealthResponse,
  HistoryItem,
} from './types/api';
import { Layout, type NavPage } from './components/Layout';
import { DashboardPage } from './pages/DashboardPage';
import { MediaAnalysisPage } from './pages/MediaAnalysisPage';
import { QualityAssessmentPage } from './pages/QualityAssessmentPage';
import { AdaptiveDetectionPage } from './pages/AdaptiveDetectionPage';
import { ForensicWorkspacePage } from './pages/ForensicWorkspacePage';
import { DetectionReportPage } from './pages/DetectionReportPage';
import { AnalysisHistoryPage } from './pages/AnalysisHistoryPage';
import { ModelEvaluationPage } from './pages/ModelEvaluationPage';

export const App: React.FC = () => {
  const [activePage, setActivePage] = useState<NavPage>('dashboard');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [loadingHistory, setLoadingHistory] = useState<boolean>(true);
  const [activeReport, setActiveReport] = useState<AnalysisReport | null>(null);
  const [loadingReport, setLoadingReport] = useState<boolean>(false);
  const [globalError, setGlobalError] = useState<string | null>(null);

  const loadBackendState = useCallback(async () => {
    setLoadingHistory(true);
    try {
      const [h, hist] = await Promise.all([fetchHealth(), fetchHistory()]);
      setHealth(h);
      setHealthError(null);
      setStats(hist.stats);
      setHistory(hist.items);
    } catch (err) {
      setHealthError(err instanceof Error ? err.message : 'Unable to reach backend API');
    } finally {
      setLoadingHistory(false);
    }
  }, []);

  useEffect(() => {
    void loadBackendState();
  }, [loadBackendState]);

  const handleAnalysisComplete = (report: AnalysisReport) => {
    setActiveReport(report);
    setGlobalError(null);
    setActivePage('report');
    void loadBackendState();
  };

  const handleSelectAnalysis = async (analysisId: string) => {
    setLoadingReport(true);
    setGlobalError(null);
    try {
      const report = await fetchAnalysisResult(analysisId);
      setActiveReport(report);
      setActivePage('report');
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : 'Failed to load analysis report.');
    } finally {
      setLoadingReport(false);
    }
  };

  const handleDeleteAnalysis = async (analysisId: string) => {
    try {
      await deleteAnalysisResult(analysisId);
      if (activeReport?.analysis_id === analysisId) {
        setActiveReport(null);
      }
      await loadBackendState();
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : 'Failed to delete analysis record.');
    }
  };

  return (
    <Layout
      activePage={activePage}
      onNavigate={setActivePage}
      health={health}
      healthError={healthError}
      activeReport={activeReport}
    >
      {globalError && (
        <div className="mb-5 flex items-center justify-between gap-4 rounded-md border border-semantic-fakeBorder bg-semantic-fakeBg px-4 py-3 text-[13px] text-semantic-fakeText">
          <span>{globalError}</span>
          <button
            type="button"
            onClick={() => setGlobalError(null)}
            className="text-[12px] font-medium underline underline-offset-2"
          >
            Dismiss
          </button>
        </div>
      )}

      {loadingReport && (
        <div className="mb-5 rounded-md border border-stone-300 bg-ivory-50 px-4 py-2.5 text-[12.5px] text-muted-600">
          Loading forensic report from backend...
        </div>
      )}

      {activePage === 'dashboard' && (
        <DashboardPage
          stats={stats}
          history={history}
          health={health}
          loading={loadingHistory}
          onNavigate={setActivePage}
          onSelectAnalysis={handleSelectAnalysis}
        />
      )}

      {activePage === 'analyze' && (
        <MediaAnalysisPage onAnalysisComplete={handleAnalysisComplete} />
      )}

      {activePage === 'quality' && (
        <QualityAssessmentPage report={activeReport} onNavigate={setActivePage} />
      )}

      {activePage === 'adaptive' && (
        <AdaptiveDetectionPage report={activeReport} onNavigate={setActivePage} />
      )}

      {activePage === 'forensics' && (
        <ForensicWorkspacePage report={activeReport} onNavigate={setActivePage} />
      )}

      {activePage === 'report' && (
        <DetectionReportPage report={activeReport} onNavigate={setActivePage} />
      )}

      {activePage === 'history' && (
        <AnalysisHistoryPage
          items={history}
          loading={loadingHistory}
          onRefresh={() => void loadBackendState()}
          onSelectAnalysis={handleSelectAnalysis}
          onDeleteAnalysis={handleDeleteAnalysis}
          onNavigate={setActivePage}
        />
      )}

      {activePage === 'evaluation' && <ModelEvaluationPage />}
    </Layout>
  );
};

export default App;
