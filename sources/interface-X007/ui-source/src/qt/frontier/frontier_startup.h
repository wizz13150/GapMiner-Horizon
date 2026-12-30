#pragma once

#include <QWidget>

enum class FrontierStartupPhase {
    Bootstrap,
    HistoryIndex,
    SourceAttach,
    LiveReady,
    Ready,
};

QString FrontierStartupPhaseLabel(FrontierStartupPhase phase);

// A small, paint-only overlay keeps the first frame legible while history and
// telemetry are attached in bounded event-loop slices.  It deliberately has
// no process-control affordances and is safe to use on the new observatory
// window only.
class FrontierStartupOverlay final : public QWidget {
public:
    explicit FrontierStartupOverlay(QWidget* parent = nullptr);

    void setProgress(FrontierStartupPhase phase, double fraction, QString detail);
    void finish();

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    FrontierStartupPhase m_phase{FrontierStartupPhase::Bootstrap};
    double m_fraction{0.0};
    QString m_detail;
};



