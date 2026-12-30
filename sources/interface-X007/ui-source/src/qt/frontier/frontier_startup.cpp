#include "frontier_startup.h"

#include <QPainter>
#include <QPainterPath>

#include <algorithm>

QString FrontierStartupPhaseLabel(FrontierStartupPhase phase)
{
    switch (phase) {
    case FrontierStartupPhase::Bootstrap: return QStringLiteral("BOOTSTRAP");
    case FrontierStartupPhase::HistoryIndex: return QStringLiteral("HISTORY INDEX");
    case FrontierStartupPhase::SourceAttach: return QStringLiteral("SOURCE ATTACH");
    case FrontierStartupPhase::LiveReady: return QStringLiteral("LIVE TELEMETRY");
    case FrontierStartupPhase::Ready: return QStringLiteral("READY");
    }
    return QStringLiteral("STARTUP");
}

FrontierStartupOverlay::FrontierStartupOverlay(QWidget* parent)
    : QWidget(parent)
{
    setAttribute(Qt::WA_TransparentForMouseEvents, true);
    setAutoFillBackground(false);
    setMinimumSize(400, 240);
}

void FrontierStartupOverlay::setProgress(FrontierStartupPhase phase,
                                          double fraction,
                                          QString detail)
{
    m_phase = phase;
    m_fraction = std::clamp(fraction, 0.0, 1.0);
    m_detail = std::move(detail);
    show();
    raise();
    update();
}

void FrontierStartupOverlay::finish()
{
    m_phase = FrontierStartupPhase::Ready;
    m_fraction = 1.0;
    m_detail = QStringLiteral("LIVE · UI READY");
    update();
    hide();
}

void FrontierStartupOverlay::paintEvent(QPaintEvent*)
{
    QPainter painter(this);
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.fillRect(rect(), QColor(1, 8, 15, 246));

    const QRectF panel = QRectF(rect()).adjusted(
        std::max<qreal>(24.0, width() * 0.18),
        std::max<qreal>(24.0, height() * 0.27),
        -std::max<qreal>(24.0, width() * 0.18),
        -std::max<qreal>(24.0, height() * 0.27));
    painter.setBrush(QColor(3, 23, 31, 252));
    painter.setPen(QPen(QColor(QStringLiteral("#2d7278")), 1));
    painter.drawRoundedRect(panel, 16, 16);

    QFont title(QStringLiteral("Segoe UI"));
    title.setPixelSize(22);
    title.setWeight(QFont::DemiBold);
    painter.setFont(title);
    painter.setPen(QColor(QStringLiteral("#e4fff8")));
    painter.drawText(panel.adjusted(28, 24, -28, -120),
                     Qt::AlignLeft | Qt::AlignTop,
                     QStringLiteral("GAPCOIN FRONTIER"));

    QFont phase(QStringLiteral("Cascadia Mono"));
    phase.setPixelSize(11);
    phase.setWeight(QFont::DemiBold);
    painter.setFont(phase);
    painter.setPen(QColor(QStringLiteral("#69efc5")));
    painter.drawText(panel.adjusted(29, 66, -29, -86),
                     Qt::AlignLeft | Qt::AlignTop,
                     FrontierStartupPhaseLabel(m_phase));
    painter.setPen(QColor(QStringLiteral("#a8c8c3")));
    painter.drawText(panel.adjusted(29, 88, -29, -64),
                     Qt::AlignLeft | Qt::AlignTop,
                     m_detail.isEmpty() ? QStringLiteral("Preparing live sources") : m_detail);

    const QRectF bar = QRectF(panel.left() + 29, panel.bottom() - 45,
                              panel.width() - 58, 10);
    painter.setPen(Qt::NoPen);
    painter.setBrush(QColor(8, 44, 51, 255));
    painter.drawRoundedRect(bar, 5, 5);
    painter.setBrush(QColor(QStringLiteral("#69efc5")));
    painter.drawRoundedRect(QRectF(bar.left(), bar.top(), bar.width() * m_fraction,
                                   bar.height()), 5, 5);
    painter.setFont(phase);
    painter.setPen(QColor(QStringLiteral("#6f9d99")));
    painter.drawText(QRectF(bar.left(), bar.bottom() + 7, bar.width(), 14),
                     Qt::AlignRight,
                     QStringLiteral("%1% ").arg(qRound(m_fraction * 100.0)));
}



