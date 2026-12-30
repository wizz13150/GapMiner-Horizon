#pragma once
#include "../../horizon_coin_status.h"
#include "../../horizon_mining_clock.h"

#include "../../horizon_coin_navigation.h"
#include "../../horizon_workspace_style.h"
#include "../../horizon_device_visuals.h"
#include "../../horizon_graph_controls.h"
#include "../../horizon_difficulty_graph.h"
#include "../../horizon_graph_tooltip.h"
#include "primecoin_history.h"
#include "primecoin_observer.h"
#include <QTimer>
#include <QPainter>
#include <QPaintEvent>
#include <QPixmap>
#include <QPushButton>
#include <QTabWidget>
#include <QLabel>
#include <QVBoxLayout>
#include <array>

namespace PrimecoinVisuals {
inline void drawBrand(QPainter& painter, qreal surfaceWidth) {
    const QColor gold(QStringLiteral("#f2c76e"));
    const QColor mint(QStringLiteral("#69efc5"));
    const QPointF center(31.0,24.5);
    const QPixmap officialLogo(QStringLiteral(":/frontier/primecoin-logo.png"));
    painter.save();
    painter.setPen(QPen(HorizonDeviceVisuals::alpha(mint,120),1.2));
    painter.drawLine(QPointF(center.x()-23,center.y()-10),
                     QPointF(center.x()+23,center.y()-10));
    painter.drawLine(QPointF(center.x()-23,center.y()+10),
                     QPointF(center.x()+23,center.y()+10));
    painter.setBrush(Qt::NoBrush);
    painter.setPen(QPen(HorizonDeviceVisuals::alpha(gold,220),1.8));
    painter.drawArc(QRectF(center.x()-22,center.y()-22,44,44),125*16,110*16);
    painter.drawArc(QRectF(center.x()-22,center.y()-22,44,44),-55*16,110*16);
    if(!officialLogo.isNull())
        painter.drawPixmap(QRectF(center.x()-17.5,center.y()-17.5,35,35),
                           officialLogo,officialLogo.rect());
    painter.setFont(HorizonDeviceVisuals::font(18,QFont::DemiBold,true));
    painter.setPen(QColor(QStringLiteral("#effffb")));
    painter.drawText(QRectF(62,2,surfaceWidth-260,25),Qt::AlignLeft|Qt::AlignVCenter,
                     QStringLiteral("PRIMECOIN HORIZON"));
    painter.setFont(HorizonDeviceVisuals::font(7,QFont::DemiBold,true));
    painter.setPen(HorizonDeviceVisuals::alpha(gold,225));
    painter.drawText(QRectF(63,29,surfaceWidth-260,14),Qt::AlignLeft|Qt::AlignVCenter,
                     QStringLiteral("PRIME-CHAIN SEARCH · CUNNINGHAM + BI-TWIN"));
    painter.setPen(HorizonDeviceVisuals::alpha(mint,205));
    painter.drawText(QRectF(surfaceWidth-220,10,208,27),Qt::AlignRight|Qt::AlignVCenter,
                     QStringLiteral("PRIMECOIN · XPM · USEFUL POW"));
    painter.restore();
}
}

class PrimecoinMiningSurface final : public QWidget {
public:
    void setResourceInventory(const QJsonArray& inventory){m_resourceInventory=inventory;update();}
    QJsonArray miningInventory() const {
        const auto live=m_snapshot["hardware_devices"].toArray();
        return !miningClockWorkers().isEmpty()&&!live.isEmpty()?live:m_resourceInventory;
    }
    bool cardMiningActive(const QString& id) const {
        return id.compare(m_snapshot["gpu_uuid"].toString(),Qt::CaseInsensitive)==0&&!miningClockWorkers().isEmpty();
    }
    QVariantList miningCardStates() const {
        QVariantList result;for(const auto& v:miningInventory()){const auto d=v.toObject();result.append(HorizonCardState(d["uuid"].toString(),d["name"].toString(d["uuid"].toString()),cardMiningActive(d["uuid"].toString())));}return result;
    }
    QVector<HorizonMiningWorker> miningClockWorkers() const {
        if(m_snapshot.isEmpty()||!m_snapshot["alive"].toBool()||!m_snapshot["gpu_identity_valid"].toBool())return {};
        auto w=horizonMiningWorker(qint64(m_snapshot["pid"].toDouble()),m_snapshot["run_id"].toString());
        return w.identity.isEmpty()?QVector<HorizonMiningWorker>{}:QVector<HorizonMiningWorker>{w};
    }
    explicit PrimecoinMiningSurface(QWidget* parent=nullptr):QWidget(parent) {
        setObjectName(QStringLiteral("primecoinMiningSurface"));
        setMinimumHeight(0);setSizePolicy(QSizePolicy::Expanding,QSizePolicy::Expanding);
        setMouseTracking(true);m_bubble=new HorizonGraphBubble(this);
        m_history=new PrimecoinHistory(this);
        m_difficultyMode = new HorizonDifficultyMode(HorizonDifficulty::Coin::Primecoin, this);
        m_difficultyMode->graph()->setSource(QStringLiteral("primecoin-pool-network-observations-v1"),
            QStringLiteral("Validated PrimecoinObserver snapshot.difficulty: actual xpmforall work.bits / 2^24 network target. UTC is telemetry observation time, NOT block time or original job time. No share/search-chain target substituted."),
            QStringLiteral("OBSERVED VIA POOL · since this UI session · no earlier history available"));
        auto* timer=new QTimer(this);
        connect(timer,&QTimer::timeout,this,[this]{
            m_snapshot=m_observer.poll();
            if(!m_snapshot.isEmpty()) {
                m_activeRun=m_snapshot["run_id"].toString()+QStringLiteral(":")+QString::number(qint64(m_snapshot["created_utc_ms"].toDouble()));
                if(!m_historyReady)m_events=m_snapshot["events"].toArray();
            }
            if(++m_historyTicks>=5){m_historyTicks=0;refreshHistory();}
            const double observationUtc=m_snapshot["utc_ms"].toDouble();
            const double networkDifficulty=m_snapshot["difficulty"].toDouble();
            const bool networkObserved=!m_snapshot.isEmpty()&&m_snapshot["connected"].toBool()
                &&m_snapshot["difficulty"].isDouble()&&m_snapshot["utc_ms"].isDouble()
                &&std::isfinite(networkDifficulty)&&networkDifficulty>0
                &&std::isfinite(observationUtc)&&observationUtc>0&&observationUtc<253402300800000.;
            m_difficultyMode->graph()->setHistoryState(networkObserved
                ? QStringLiteral("OBSERVED VIA POOL · since this UI session · observation UTC, not block time")
                : QStringLiteral("SOURCE DISCONNECTED · earlier genuine observations retained; no carry-forward"));
            if(networkObserved)m_difficultyMode->graph()->appendObservation(
                HorizonDifficulty::Coin::Primecoin,QStringLiteral("primecoin-pool-network-observations-v1"),
                qint64(observationUtc),networkDifficulty);
            update();
        });
        timer->start(1000);
    }
    HorizonDifficultyGraph* networkDifficultyGraph() const
    { return m_difficultyMode->graph(); }
    QJsonObject graphQaState() const {
        qint64 displayed=0;for(const auto& value:m_events){const auto e=value.toArray();displayed+=e.size()>3?e[3].toInteger():1;}
        return {{"range",m_range},{"current_only",m_currentOnly},{"displayed_events",double(displayed)},
            {"retained_events",double(m_historyCount)},{"ready",m_historyReady}};
    }

protected:
    void mousePressEvent(QMouseEvent* event) override {
        if(event->button()!=Qt::LeftButton){QWidget::mousePressEvent(event);return;}
        m_bubble->hide();
        const QRectF graph=HorizonGraphControls::miningPanel(width(),height(),345);
        for(int i=0;i<int(FrontierTimeRangePresetCount);++i)
            if(HorizonGraphControls::timeRangeButton(graph,i).contains(event->position())){m_range=i;refreshHistory();update();return;}
        if(HorizonGraphControls::reset(graph).contains(event->position())){m_range=3;refreshHistory();update();return;}
        if(HorizonGraphControls::current(graph).contains(event->position())){m_currentOnly=true;refreshHistory();update();return;}
        if(HorizonGraphControls::history(graph).contains(event->position())){m_currentOnly=false;refreshHistory();update();return;}
        QWidget::mousePressEvent(event);
    }
    void leaveEvent(QEvent* event) override {m_bubble->hide();QWidget::leaveEvent(event);}
    void mouseMoveEvent(QMouseEvent* event) override {
        const Hit* picked=nullptr;double distance=14.;
        for(const auto& hit:m_hits){const double d=std::hypot(hit.point.x()-event->position().x(),hit.point.y()-event->position().y());if(d<distance){distance=d;picked=&hit;}}
        if(!picked){m_bubble->hide();return;}
        const auto e=picked->event;const auto utc=QDateTime::fromMSecsSinceEpoch(qint64(e[0].toDouble()),Qt::UTC);
        const int type=e[2].toInt();const QString name=type==1?QStringLiteral("CUNNINGHAM 1"):type==2?QStringLiteral("CUNNINGHAM 2"):QStringLiteral("BI-TWIN");
        QString html=QStringLiteral("<div class='headline'>PRIMECOIN · %1 · LENGTH %2</div><div class='device'>Miner-reported candidate · pool acceptance is separate</div><table>").arg(name).arg(e[1].toInt());
        html+=HorizonGraphTooltip::row("OBSERVED LOCAL",utc.toLocalTime().toString(Qt::ISODateWithMs));
        html+=HorizonGraphTooltip::row("OBSERVED UTC",utc.toString(Qt::ISODateWithMs));
        html+=HorizonGraphTooltip::row("SOURCE",e.size()>4?e[4].toString():m_activeRun);
        const auto count=e.size()>3?e[3].toInteger(1):1;
        html+=HorizonGraphTooltip::row("POINT / CLUSTER",QStringLiteral("%1 recorded candidate(s)").arg(count));
        if(count>1&&e.size()>6)html+=HorizonGraphTooltip::row("THROUGH UTC",QDateTime::fromMSecsSinceEpoch(e[6].toInteger(),Qt::UTC).toString(Qt::ISODateWithMs));
        html+=HorizonGraphTooltip::row("PROOF STATUS","Reported chain; no individual ACK association in reference log.");
        html+="</table>";m_bubble->present(this,event->position(),picked->point,html,picked->color);
    }
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);painter.setRenderHint(QPainter::Antialiasing,true);
        const QRectF bounds(rect());painter.fillRect(bounds,HorizonDeviceVisuals::canvasBrush(bounds));
        PrimecoinVisuals::drawBrand(painter,width());
        constexpr qreal summaryTop=52.;
        const bool common=m_snapshot["mode"].toString()=="COMMON ENGINE P0";
        const std::array<QString,5> labels{QStringLiteral("PRIMECOIN ENGINE"),common?QStringLiteral("CHAINS/S · PRP/S"):QStringLiteral("CHAINS/S · INPUTS/S"),
            QStringLiteral("CHAIN TYPES"),QStringLiteral("POOL A/R/S/E"),QStringLiteral("NETWORK TARGET")};
        const bool active=!miningClockWorkers().isEmpty();
        const QString testLabel=m_snapshot["experiment_label"].toString(QStringLiteral("P0"));
        const QString engine=common?QStringLiteral("TEST %1 · COMMON").arg(testLabel):QStringLiteral("POOL REFERENCE");
        const QColor runFlag=common?QColor("#ffad4a"):QColor("#7fd8ff");
        const auto count=m_snapshot["counts"].toObject();
        const auto now=QDateTime::currentMSecsSinceEpoch();
        const bool reportFresh=active&&now-qint64(m_snapshot["report_utc_ms"].toDouble())<90000;
        const auto number=[](const QJsonValue& v,int decimals=1){return v.isDouble()?QString::number(v.toDouble(),'f',decimals):QStringLiteral("—");};
        const QString fermat=reportFresh?number(QJsonValue(m_snapshot["fermat_s"].toDouble()/1e6),2)+"M":QStringLiteral("—");
        const std::array<QString,5> values{active?engine+QStringLiteral(" · 1 GPU"):QStringLiteral("NO FRESH ATTACHMENT"),
            active?number(m_snapshot["found_ge7_s60"],3)+" · "+fermat:QStringLiteral("— · —"),
            QStringLiteral("C1 / C2 / BI-TWIN"),active?QStringLiteral("%1/%2/%3/%4").arg(count["accepted"].toInt()).arg(count["rejected"].toInt()).arg(count["stale"].toInt()).arg(count["errors"].toInt()):QStringLiteral("—/—/—/—"),
            active&&m_snapshot["connected"].toBool()?number(m_snapshot["difficulty"],6):QStringLiteral("NOT CONNECTED")};
        const std::array<QColor,5> colors{QColor("#69efc5"),QColor("#7fd8ff"),QColor("#ffad4a"),QColor("#cf8cff"),QColor("#f2c76e")};
        constexpr qreal gap=5.;const qreal tileWidth=(width()-16.-4.*gap)/5.;
        for(int i=0;i<5;++i){
            const QRectF tile(8+i*(tileWidth+gap),summaryTop,tileWidth,36);
            painter.setPen(QPen(HorizonDeviceVisuals::alpha(colors[i],155),1));painter.setBrush(QColor(2,18,25,235));painter.drawRoundedRect(tile,7,7);
            painter.setPen(HorizonDeviceVisuals::alpha(colors[i],205));painter.setFont(HorizonDeviceVisuals::font(6,QFont::DemiBold,true));
            painter.drawText(tile.adjusted(7,3,-7,-18),Qt::AlignRight|Qt::AlignVCenter,labels[i]);
            painter.setPen(QColor("#e8fffb"));painter.setFont(HorizonDeviceVisuals::font(9,QFont::DemiBold,true));
            painter.drawText(tile.adjusted(7,15,-7,-3),Qt::AlignRight|Qt::AlignVCenter,
                QFontMetrics(painter.font()).elidedText(values[i],Qt::ElideLeft,qFloor(tile.width()-14)));
        }
        const qreal deviceHeight=150; // Riecoin's measured-Q tables are not part of Primecoin.
        const QRectF devices(8,summaryTop+44,width()-16,deviceHeight);
        const auto inventory=miningInventory();
        qreal totalWeight=0;for(const auto& value:inventory)totalWeight+=value.toObject()["kind"].toString()=="CPU"?.55:1.;
        const qreal unit=(devices.width()-8*(inventory.size()-1))/std::max(1.,totalWeight);
        qreal cardLeft=devices.left();
        for(const auto& value:inventory){
            const auto hw=value.toObject();const QString id=hw["uuid"].toString();
            const bool cpu=hw["kind"].toString()=="CPU",running=cardMiningActive(id);
            const QRectF card(cardLeft,devices.top(),unit*(cpu?.55:1.),devices.height());cardLeft=card.right()+8;
            HorizonDeviceVisuals::frame(painter,card,QColor("#69efc5"),running);
            painter.setPen(QColor("#7fd8ff"));painter.setFont(HorizonDeviceVisuals::font(8,QFont::DemiBold,true));
            QString name=hw["name"].toString(id);name.remove("NVIDIA GeForce ");if(cpu)name=id+" · "+name;
            painter.drawText(card.adjusted(10,7,-10,-7),Qt::AlignTop|Qt::AlignLeft,QFontMetrics(painter.font()).elidedText(name,Qt::ElideRight,qFloor(card.width()-(running?95:20))));
            if(running){
                // Explicit colored flag, not only a label or a rate color.
                const QPointF pole(card.right()-76,card.top()+7);
                painter.setPen(QPen(runFlag,1.5));painter.drawLine(pole,pole+QPointF(0,17));
                painter.setBrush(runFlag);
                painter.drawPolygon(QPolygonF{pole,pole+QPointF(15,0),pole+QPointF(11,5),pole+QPointF(15,10),pole+QPointF(0,10)});
                painter.setFont(HorizonDeviceVisuals::font(7,QFont::DemiBold,true));
                painter.drawText(QRectF(pole.x()+20,pole.y()-1,50,15),Qt::AlignLeft|Qt::AlignVCenter,common?QStringLiteral("TEST"):QStringLiteral("REF"));
                painter.setPen(QColor("#7fd8ff"));
            }
            painter.setFont(HorizonDeviceVisuals::font(6,QFont::Normal,true));
            painter.drawText(card.adjusted(10,24,-10,-7),Qt::AlignTop|Qt::AlignLeft,running?engine+QStringLiteral(" · PID %1").arg(m_snapshot["pid"].toInt()):QStringLiteral("OFF · TELEMETRY DISABLED"));
            const bool freshHW=running&&!hw.isEmpty()&&now-qint64(hw["utc_ms"].toDouble())<10000;
            const std::array<QString,7> metricLabels{cpu?"HOST":"GPU",cpu?"RAM":"VRAM","W","°C",common?"PRP/s":"IN/s","≥7/s","CPD est"};
            const std::array<QColor,7> metricColors{QColor("#69d7ff"),QColor("#86b5ff"),QColor("#f2cd69"),QColor("#ff907d"),QColor("#bf9bff"),QColor("#69efc5"),QColor("#ffb95e")};
            const QString memory=cpu?(number(hw["ram"],0)+"%"):(QString::number(100.*hw["memory_used"].toDouble()/std::max(1.,hw["memory_total"].toDouble()),'f',1)+"%");
            const std::array<QString,7> metricValues{freshHW?number(hw["busy"],0)+"%":"—",freshHW?memory:"—",freshHW?number(hw["watts"],0):"—",freshHW?number(hw["temperature"],0):"—",running?fermat:"—",running?number(m_snapshot["found_ge7_s60"],3):"—",running&&reportFresh?number(m_snapshot["estimated_cpd"],2):"—"};
            const int gauges=cpu?4:7;
            const double memoryPercent=cpu?hw["ram"].toDouble():100.*hw["memory_used"].toDouble()/std::max(1.,hw["memory_total"].toDouble());
            const std::array<double,7> numeric{freshHW?hw["busy"].toDouble():0.,freshHW?memoryPercent:0.,freshHW?hw["watts"].toDouble():0.,freshHW?hw["temperature"].toDouble():0.,running&&reportFresh?m_snapshot["fermat_s"].toDouble():0.,running?m_snapshot["found_ge7_s60"].toDouble():0.,running&&reportFresh?m_snapshot["estimated_cpd"].toDouble():0.};
            for(int i=0;i<gauges;++i)HorizonDeviceVisuals::gauge(painter,QPointF(card.left()+card.width()*(i+.5)/gauges,card.top()+73),std::min(22.,card.width()/gauges*.37),
                m_meterScale.fraction(id+QString::number(i)+(i==4?(common?"PRP":"INPUT"):""),numeric[i],(i==0||i==1||i==3)?100.:i==2?hw["power_limit"].toDouble():0.),metricColors[i],metricValues[i],metricLabels[i],std::max(16.,card.width()/gauges-4.),5,7);
            painter.setFont(HorizonDeviceVisuals::font(7,QFont::Normal,true));painter.setPen(QColor("#a1d6db"));
            const QString footer=running?(QStringLiteral("A %1 · R %2 · stale %3 · errors %4\n")+(common?QStringLiteral("≥7/s: last 60s · CPD estimated · %1").arg(m_snapshot["phase"].toString()):QStringLiteral("≥7/s: last 60s · CPD estimated, not XPM/day")))
                .arg(count["accepted"].toInt()).arg(count["rejected"].toInt()).arg(count["stale"].toInt()).arg(m_snapshot["reported_gpu_errors"].toInt()):cpu?QStringLiteral("No Primecoin CPU engine\nLoad + RAM: shared host totals"):QStringLiteral("No Primecoin GPU engine\nHardware activity: all tasks");
            painter.drawText(QRectF(card.left()+10,card.top()+115,card.width()-20,32),Qt::AlignLeft|Qt::AlignVCenter,footer);
        }
        if(deviceHeight==150) {
        const QRectF rail=HorizonGraphControls::miningRail(width(),273,HorizonGraphControls::miningPanel(width(),height(),345));const QColor accent("#69efc5"),verify("#7fd8ff");
        const qreal productionY=HorizonGraphControls::railLineY(rail,0),verificationY=HorizonGraphControls::railLineY(rail,1);
        painter.setPen(QPen(QColor("#18434d"),1));painter.setBrush(QColor(2,17,23,235));painter.drawRoundedRect(rail,12,12);
        painter.setPen(QPen(HorizonDeviceVisuals::alpha(accent,175),2));painter.drawLine(QPointF(rail.left()+38,productionY),QPointF(rail.right()-38,productionY));
        painter.setPen(QPen(HorizonDeviceVisuals::alpha(verify,150),2));painter.drawLine(QPointF(rail.left()+38,verificationY),QPointF(rail.right()-38,verificationY));
        const QPointF sourceNode(rail.left()+18,rail.center().y());
        const QPointF resultNode(rail.right()-18,rail.center().y());
        painter.setBrush(QColor("#07333a"));painter.setPen(QPen(accent,1.8));
        painter.drawEllipse(sourceNode,20,20);
        const QPixmap primecoinLogo(QStringLiteral(":/frontier/primecoin-logo.png"));
        if(!primecoinLogo.isNull())
            painter.drawPixmap(QRectF(sourceNode.x()-16,sourceNode.y()-16,32,32),
                               primecoinLogo,primecoinLogo.rect());
        painter.setBrush(QColor("#07333a"));painter.setPen(QPen(accent,1.8));
        painter.drawEllipse(resultNode,18,18);
        painter.setPen(QColor("#d9fff8"));painter.setFont(HorizonDeviceVisuals::font(11,QFont::DemiBold,true));
        painter.drawText(QRectF(resultNode.x()-14,resultNode.y()-12,28,24),
                         Qt::AlignCenter,QStringLiteral("X"));
        painter.setFont(HorizonDeviceVisuals::font(7,QFont::DemiBold,true));painter.setPen(accent);
        painter.drawText(QRectF(rail.left()+45,rail.top()+2,rail.width()-90,14),Qt::AlignCenter,QStringLiteral("PRIMECOIN PRIME-CHAIN PIPELINE"));
        const QRectF candidatePill(rail.left()+104,productionY-9,rail.width()-208,18);
        const QRectF exactPill(rail.left()+104,verificationY-9,rail.width()-208,18);
        painter.setPen(QPen(QColor("#17444d"),1));painter.setBrush(QColor(2,17,23,245));
        painter.drawRoundedRect(candidatePill,7,7);painter.drawRoundedRect(exactPill,7,7);
        const auto experiment=m_snapshot["experiment"].toObject();
        const QString pipeline=common?QStringLiteral("COMMON SIEVE → GPU PRP → %1 · %2").arg(m_snapshot["cuda_verifier"].toBool()?QStringLiteral("INDEPENDENT CUDA VERIFIER"):QStringLiteral("EXACT CPU VERIFIER"),m_snapshot["phase"].toString()):experiment.isEmpty()?(active?QStringLiteral("ORIGIN + SIEVE → FERMAT · TARGET AUTO · REFERENCE RUN"):QStringLiteral("ORIGIN + SIEVE · WAITING FOR PRIMECOIN ENGINE")):
            QStringLiteral("COMMON CORE TEST · %1 · %2 CASES · NOT A MINING RATE").arg(experiment["state"].toString()).arg(experiment["cases"].toInt());
        painter.setPen(QColor("#9fded7"));painter.drawText(candidatePill.adjusted(7,0,-7,0),Qt::AlignCenter,pipeline);
        painter.setPen(QColor("#8fc7e1"));painter.drawText(exactPill.adjusted(7,0,-7,0),Qt::AlignCenter,
            active?QStringLiteral("CUNNINGHAM / BI-TWIN → xpmforall.org · POOL ACCEPTED %1").arg(count["accepted"].toInt()):QStringLiteral("CUNNINGHAM / BI-TWIN · DISCONNECTED"));
        }
        const QRectF graph=HorizonGraphControls::miningPanel(width(),height(),345);
        m_difficultyMode->position(graph,16);m_hits.clear();
        if(m_difficultyMode->active()){m_bubble->hide();return;}
        painter.setPen(QPen(QColor("#18434d"),1));painter.setBrush(QColor(1,13,19,220));painter.drawRoundedRect(graph,14,14);
        painter.setPen(QColor("#78b9c6"));painter.setFont(HorizonDeviceVisuals::font(8,QFont::DemiBold,true));
        painter.drawText(graph.adjusted(16,7,-16,-8),Qt::AlignTop|Qt::AlignLeft,QStringLiteral("SHARE CANDIDATES · C1 / C2 / BI-TWIN"));
        for(int i=0;i<int(FrontierTimeRangePresetCount);++i)HorizonGraphControls::drawTimeRange(painter,HorizonGraphControls::timeRangeButton(graph,i),i,m_range==i);
        HorizonGraphControls::drawReset(painter,HorizonGraphControls::reset(graph),m_range!=3);
        HorizonGraphControls::drawToggle(painter,HorizonGraphControls::current(graph),QStringLiteral("CURRENT RUN"),m_currentOnly);
        HorizonGraphControls::drawToggle(painter,HorizonGraphControls::history(graph),QStringLiteral("FULL HISTORY"),!m_currentOnly);
        painter.setFont(HorizonDeviceVisuals::font(7,QFont::Normal,true));painter.setPen(QColor("#78b9c6"));
        painter.drawText(QRectF(graph.left()+122,graph.top()+30,std::max(1.,graph.width()-706),18),Qt::AlignLeft,
            QFontMetrics(painter.font()).elidedText(m_historyState,Qt::ElideRight,std::max(1,int(graph.width()-706))));
        const QRectF plot=graph.adjusted(68,62,-24,-42);painter.setPen(QPen(QColor("#10333d"),1));
        for(int i=0;i<=6;++i){const qreal x=plot.left()+plot.width()*i/6.;painter.drawLine(QPointF(x,plot.top()),QPointF(x,plot.bottom()));}
        const auto chainY=[&](int length){return plot.bottom()-(length-6.5)/(m_maxLength-6.)*plot.height();};
        const int tickStep=std::max(1,(m_maxLength-6)/6);
        for(int length=7;length<=m_maxLength;length+=tickStep){const qreal y=chainY(length);painter.drawLine(QPointF(plot.left(),y),QPointF(plot.right(),y));}
        const auto& preset=FrontierTimeRangePresets[m_range];
        const qint64 first=m_historyFirst?m_historyFirst:m_events.isEmpty()?now-60000:qint64(m_events.first().toArray().first().toDouble());
        const qint64 left=preset.allHistory?first:now-preset.spanMs;
        for(int len=7;len<=m_maxLength;len+=tickStep){const qreal y=chainY(len);painter.setPen(QColor("#78b9c6"));painter.drawText(QRectF(plot.left()-40,y-9,32,18),Qt::AlignRight|Qt::AlignVCenter,QString::number(len));}
        painter.save();painter.setClipRect(plot);
        for(const auto& entry:m_events){const auto e=entry.toArray();if(e.size()<3)continue;const auto t=qint64(e[0].toDouble());if(t<left||t>now)continue;
            const qreal x=plot.left()+double(t-left)/std::max<qint64>(1,now-left)*plot.width();
            const qreal y=chainY(e[1].toInt());
            const QColor color(e[2].toInt()==1?"#69efc5":e[2].toInt()==2?"#7fd8ff":"#ffad4a");
            painter.setPen(Qt::NoPen);painter.setBrush(color);painter.drawEllipse(QPointF(x,y),3.2,3.2);
            if(plot.contains(QPointF(x,y)))m_hits.append({QPointF(x,y),e,color});
        }painter.restore();
        if(m_events.isEmpty()){painter.setPen(QColor("#436e77"));painter.drawText(plot,Qt::AlignCenter,QStringLiteral("WAITING FOR FIRST REPORTED PRIMECOIN CHAIN"));}
        for(int i=0;i<=6;++i){const auto t=left+(now-left)*i/6;painter.setPen(QColor("#78b9c6"));painter.drawText(QRectF(plot.left()+plot.width()*i/6.-36,plot.bottom()+3,72,16),Qt::AlignCenter,QDateTime::fromMSecsSinceEpoch(t,Qt::UTC).toString("HH:mm:ss"));}
        painter.setPen(QColor("#5d9eaa"));painter.drawText(QRectF(plot.left(),plot.bottom()+18,plot.width(),16),Qt::AlignCenter,QStringLiteral("TIME · UTC"));
        painter.save();painter.translate(graph.left()+14,plot.center().y());painter.rotate(-90.);
        painter.drawText(QRectF(-plot.height()/2.,-8,plot.height(),16),Qt::AlignCenter,QStringLiteral("CHAIN LENGTH"));painter.restore();
    }
private:
    void refreshHistory() {
        const auto now=QDateTime::currentMSecsSinceEpoch();const auto preset=FrontierTimeRangePresets[m_range];
        const int range=m_range;const bool current=m_currentOnly;const QString run=m_activeRun;
        m_history->query(preset.allHistory?0:now-preset.spanMs,now,std::max(1,width()-108),current?run:QString{},
            [this,range,current,run](PrimecoinHistory::Frame frame){
                if(range!=m_range||current!=m_currentOnly||run!=m_activeRun){refreshHistory();return;}
                if(frame.error.isEmpty()){m_events=frame.points;m_historyReady=true;m_historyCount=frame.count;m_historyFirst=frame.first;m_maxLength=frame.maxLength;m_historyState=QStringLiteral("%1 archived candidates · no block reset").arg(frame.count);}
                else m_historyState=frame.error;
                update();
            });
    }
    struct Hit {QPointF point;QJsonArray event;QColor color;};QVector<Hit> m_hits;
    HorizonGraphBubble* m_bubble{};PrimecoinHistory* m_history{};
    QString m_activeRun,m_historyState{QStringLiteral("Loading persistent history…")};
    bool m_currentOnly{true},m_historyReady{};int m_historyTicks{4},m_maxLength{11};qint64 m_historyFirst{},m_historyCount{};
    HorizonDifficultyMode* m_difficultyMode{};
    HorizonDeviceVisuals::DynamicGaugeScale m_meterScale;
    QJsonArray m_resourceInventory;
    PrimecoinObserver m_observer;QJsonObject m_snapshot;QJsonArray m_events;int m_range{3};
};

// Navigation-only adapter. No Gapcoin/Riecoin engine, wallet, pool, archive or
// credentials are reused as Primecoin data. Backend integration is intentionally
// absent until a separate Primecoin engine contract is implemented and tested.
class PrimecoinWorkspace final : public QWidget {
    PrimecoinMiningSurface* m_miningSurface{};
public:
    QVariantList miningCardStates() const {return m_miningSurface?m_miningSurface->miningCardStates():QVariantList{};}
    void setResourceInventory(const QJsonArray& inventory){if(m_miningSurface)m_miningSurface->setResourceInventory(inventory);}
    explicit PrimecoinWorkspace(QWidget* parent=nullptr):QWidget(parent) {
        setObjectName(QStringLiteral("primecoinWorkspace"));
        setStyleSheet(HorizonWorkspaceControlStyle());
        auto* root=new QVBoxLayout(this);root->setContentsMargins(0,0,0,0);root->setSpacing(0);
        auto* tabs=new QTabWidget(this);tabs->setObjectName(QStringLiteral("primecoinTabs"));
        const QStringList titles{QStringLiteral("MINING"),QStringLiteral("CONFIG"),QStringLiteral("POOL"),
                                 QStringLiteral("PRIMECOIN SCIENCE"),QStringLiteral("ARCHIVE")};
        const QStringList details{
            QStringLiteral("Primecoin mining engine is not implemented. No jobs are running."),
            QStringLiteral("Primecoin configuration will be independent of Gapcoin and Riecoin."),
            QStringLiteral("No Primecoin pool or wallet is connected. No shares are submitted."),
            QStringLiteral("No Primecoin results yet. This workspace will contain prime-chain analysis."),
            QStringLiteral("No Primecoin archive yet. Results from other coins are not mixed here.")};
        for(int i=0;i<titles.size();++i){
            auto* page=new QWidget(tabs);auto* layout=new QVBoxLayout(page);
            layout->setContentsMargins(i==0?8:24,i==0?8:20,i==0?8:24,i==0?8:20);
            if(i==0){
                auto* surface=new PrimecoinMiningSurface(page);m_miningSurface=surface;
                layout->addWidget(new HorizonMiningClockStrip("primecoin",[surface]{return surface->miningClockWorkers();},page));
                layout->addWidget(surface,1);
                tabs->addTab(page,titles[i]);
                continue;
            }
            auto* heading=new QLabel(QStringLiteral("PRIMECOIN · %1").arg(titles[i]),page);
            heading->setFont(HorizonDeviceVisuals::font(16,QFont::DemiBold,true));
            layout->addWidget(heading);
            auto* state=new QLabel(QStringLiteral("ENGINE NOT IMPLEMENTED"),page);
            state->setObjectName(QStringLiteral("primecoinUnavailable"));layout->addWidget(state);
            auto* detail=new QLabel(details[i],page);detail->setWordWrap(true);layout->addWidget(detail);
            if(i==1){auto* start=new QPushButton(QStringLiteral("START PRIMECOIN · UNAVAILABLE"),page);
                start->setEnabled(false);layout->addWidget(start);}
            layout->addStretch();tabs->addTab(page,titles[i]);
        }
        root->addWidget(HorizonCoinNavigation(tabs,{
            {"01  MINING","PRIME CHAIN SEARCH"},{"02  CONFIG","WALLET + ENGINES"},
            {"03  POOL","NETWORK + WORKER"},{"04  PRIMECOIN SCIENCE","CHAIN LENS"},
            {"05  ARCHIVE","PROOF + OUTCOMES"}},this));
        root->addWidget(tabs,1);
    }
};
