#include "riecoin_card_layout.h"
#include "riecoin_measured_ratios.h"
#include "riecoin_short_rate.h"
#include "horizon_validated_survival.h"
#include "horizon_measured_yield_panel.h"
#include "coins/primecoin/primecoin_workspace.h"
#include "device_strip_layout.h"
#include "horizon_coin_navigation.h"
#include "horizon_workspace_style.h"
#include "horizon_graph_controls.h"
#include "golden_s6_identity.h"
#include <QApplication>
#include <QImage>
#include <QPainter>
#include <QDebug>
#include <array>
#include <cstdio>
#include <cstdlib>

int main(int argc,char** argv) {
    qputenv("QT_QPA_PLATFORM","offscreen");
    QApplication app(argc,argv);
    unsigned checks=0;
    const auto check=[&](bool ok){++checks;if(!ok){std::fprintf(stderr,"Riecoin card layout check %u failed\n",checks);std::exit(1);}};
    using namespace RiecoinCardLayout;
    // A Riecoin request must not restyle the shared Gapcoin/Primecoin cards.
    check(HorizonDeviceVisuals::font(13,QFont::DemiBold,true).family()==QStringLiteral("Cascadia Mono"));
    const auto paintedPercent=[](const QString& value,bool riecoin){
        QImage result(100,110,QImage::Format_ARGB32_Premultiplied);result.fill(Qt::transparent);
        QPainter painter(&result);
        HorizonDeviceVisuals::gauge(painter,QPointF(50,50),22,.5,QColor("#69efc5"),value,"GPU",44,4,7,riecoin);
        painter.end();return result;
    };
    check(paintedPercent("1.0%",false)!=paintedPercent("1%",false));
    check(paintedPercent("1.0%",true)==paintedPercent("1%",true));
    for(const int hostHeight:{520,600,650,700,900}){
        const auto panel=HorizonGraphControls::miningPanel(1280,std::max(hostHeight,SurfaceMinimumHeight),GraphTop);
        check(panel.top()-CardTop-18>=Height+141);
    }
    {
        const QRectF area(0,0,1050,77);const auto plot=HorizonValidatedSurvival::plotRect(area);
        RiecoinMeasuredYield::Snapshot counts;counts.cells[RiecoinMeasuredYield::Validated][2][3]={700,true,false};
        QVector<HorizonValidatedSurvival::Lane> lanes{{"Fixture GPU",QColor("#69efc5"),counts}};
        const auto q7=HorizonValidatedSurvival::tooltip(QPointF(plot.center().x(),40),area,lanes);
        check(q7.contains("Q7")&&q7.contains("Fixture GPU: 700*")&&q7.contains("Confirmed blocks: N/D"));
        const auto q9=HorizonValidatedSurvival::tooltip(QPointF(plot.right(),40),area,lanes);
        check(q9.contains("Q9")&&q9.contains("Fixture GPU: N/D"));
        check(HorizonValidatedSurvival::tooltip(QPointF(-1,-1),area,lanes).isEmpty());
    }
    {
        QHash<QString,QString> measured{{"q0_entered","21910"},{"q0_passed","1000"},
            {"member_tested","[2400,2500,2600,2700,2800,2900]"},
            {"member_prp_passed","[100,100,100,100,100,100]"},
            {"r_star","999"},{"r_vector","[1,1,1,1,1,1,1]"}};
        const auto r=riecoinMeasuredRatios(measured);
        check(r[0]=="21.91"&&r[1]=="24.00"&&r[6]=="29.00");
        measured["member_prp_passed"]="[0,100,100,100,100,3000]";
        const auto invalid=riecoinMeasuredRatios(measured);check(invalid[1]=="—"&&invalid[6]=="—");
        measured.remove("member_tested");check(riecoinMeasuredRatios(measured)[2]=="—");
        check(riecoinMeasuredRatios({{"r_star","999"}})[0]=="—");
    }
    {
        RiecoinShortRate rate;check(!rate.observe("A",0,0));
        check(rate.observe("A",100,1).value()==100.);
        check(rate.observe("A",900,5).value()==180.); // weighted duration, not mean(100,200)
        check(rate.observe("A",900,6).value()==160.); // exact 5s, includes zero-work interval
        check(!rate.observe("B",200,1));check(rate.observe("B",300,2).value()==100.);
        check(!rate.observe("B",10,3));check(!rate.observe("B",10,20)); // counter reset / gap
    }
    check(GoldenS6Identity::cuda(QString::fromLatin1(GoldenS6Identity::Cuda).toUpper()));
    check(GoldenS6Identity::crt(QString::fromLatin1(GoldenS6Identity::Crt).toUpper()));
    check(!GoldenS6Identity::cuda(QString(64,'0'))&&!GoldenS6Identity::crt(QString{}));
    {
        HorizonTimeRangeSelector selector;selector.show();selector.setSelected(8);
        int selected=-1;selector.setSelectionHandler([&](int index){selected=index;});
        const QRectF referenceGraph(0,0,1180,300);
        QImage reference(227,41,QImage::Format_ARGB32_Premultiplied);reference.fill(Qt::transparent);
        QPainter p(&reference);p.setRenderHint(QPainter::Antialiasing);
        for(int i=0;i<int(FrontierTimeRangePresetCount);++i) {
            const auto source=HorizonGraphControls::timeRangeButton(referenceGraph,i);
            const auto local=HorizonGraphControls::timeRangeButton(i);
            check(source.translated(-HorizonGraphControls::timeRangePanel(referenceGraph).topLeft())==local);
            check(local.size()==QSizeF(43,19)&&selector.rect().contains(local.toRect()));
            HorizonGraphControls::drawTimeRange(p,local,i,i==8);
            QMouseEvent click(QEvent::MouseButtonPress,local.center(),local.center(),Qt::LeftButton,Qt::LeftButton,Qt::NoModifier);
            QCoreApplication::sendEvent(&selector,&click);check(selected==i);
        }
        p.end();
        QImage rendered(227,41,QImage::Format_ARGB32_Premultiplied);rendered.fill(Qt::transparent);
        selector.render(&rendered,QPoint(),QRegion(),QWidget::DrawChildren);
        check(reference==rendered); // Shared Golden painter, not a second styling approximation.
    }
    {
        QWidget gapcoin, riecoin;
        riecoin.setStyleSheet(HorizonWorkspaceControlStyle());
        QTabWidget gapTabs(&gapcoin), ricTabs(&riecoin);
        for (auto* tabs : {&gapTabs, &ricTabs}) for (int i=0;i<6;++i) tabs->addTab(new QWidget, QString::number(i));
        const auto items = {std::pair<const char*,const char*>{"01 MINING","ENGINE"},
            {"02 CONFIG","SETTINGS"},{"03 POOL","NETWORK"},{"04 SCIENCE","RESEARCH"},
            {"05 ARCHIVE","HISTORY"},{"06 TOOLS","TOOLS"}};
        auto* gapNav=HorizonCoinNavigation(&gapTabs,items,&gapcoin);
        auto* ricNav=HorizonCoinNavigation(&ricTabs,items,&riecoin);
        for(auto* nav:{gapNav,ricNav}) { nav->resize(1180,58); nav->ensurePolished(); nav->layout()->activate(); }
        const auto gapButtons=gapNav->findChildren<QPushButton*>();
        const auto ricButtons=ricNav->findChildren<QPushButton*>();
        check(gapButtons.size()==6 && ricButtons.size()==6);
        for(int i=0;i<6;++i) {
            check(gapButtons[i]->geometry()==ricButtons[i]->geometry());
            check(ricButtons[i]->height()==45 && ricNav->rect().contains(ricButtons[i]->geometry()));
        }
    }
    const std::array<QString,15> cases{
        "439,009.2","999,999.9","1,000,000","75000000000","18446744073709551615",
        "0.0000000123","23.845","97%","24576 MiB","N/A","—","0","999.49","0.00123","0.0027"};
    for(double width:{500.,520.,600.,650.}){
        const QRectF card(8,8,width,Height);
        for(int index=0;index<7;++index){
            const auto g=gauge(card,index,7);
            check(card.contains(g.ring));check(card.contains(g.label));check(card.contains(g.value));
            check(g.label.top()-g.ring.bottom()<=0);
            check(g.label.bottom()<card.top()+DetailTop);
            for(const QString& input:cases){
                const QString text=compact(input);
                check(QFontMetricsF(fittedFont(text,g.value)).horizontalAdvance(text)<=g.value.width());
            }
        }
    }
    check(compact(1000000.).endsWith('M'));
    check(compact(439009.2)==QStringLiteral("439K"));
    check(compact(700000.)==QStringLiteral("700K"));
    check(compact(2500000.)==QStringLiteral("2.50M"));
    check(rateFraction(200000.)>0.70 && rateFraction(200000.)<1.0);
    check(rateFraction(700000.)>rateFraction(200000.));
    check(rateFraction(2500000.)>rateFraction(700000.));
    check(rateFraction(100000000.)==1.0);
    double instantaneous=0.;
    check(instantaneousDeltaRate(0.,0.,4700000.,0.1,instantaneous));
    check(std::abs(instantaneous-47000000.)<0.001);
    check(instantaneousDeltaRate(4700000.,0.1,5170000.,1.1,instantaneous));
    check(std::abs(instantaneous-470000.)<0.001);
    check(instantaneousDeltaRate(5170000.,1.1,5170000.,1.6,instantaneous));
    check(std::abs(instantaneous)<0.001);
    check(!instantaneousDeltaRate(5170000.,1.6,5169999.,2.0,instantaneous));
    check(!instantaneousDeltaRate(5170000.,1.6,6000000.,1.6,instantaneous));
    check(compact(.0027)==QStringLiteral("0.00270"));
    check(compact(std::numeric_limits<double>::infinity())==QStringLiteral("—"));
    PrimecoinWorkspace primecoin;
    auto* tabs=primecoin.findChild<QTabWidget*>(QStringLiteral("primecoinTabs"));
    check(tabs&&tabs->count()==5);
    check(primecoin.findChild<QWidget*>(QStringLiteral("primecoinMiningSurface"))!=nullptr);
    for(auto* button:primecoin.findChildren<QPushButton*>()){
        if(button->text().startsWith(QStringLiteral("START PRIMECOIN")))check(!button->isEnabled());
        if(button->text().startsWith(QStringLiteral("05  ARCHIVE"))){button->click();check(tabs->currentIndex()==4);}
    }
    for(int count:{0,1,2,4,16,64}){
        const double total=FrontierDeviceStripTotalWidth(count,520.,14.);
        check(FrontierDeviceStripMaximumScroll(total,1100.)>=0);
    }
    if(argc>1){
        QImage image(1100,320,QImage::Format_ARGB32_Premultiplied);image.fill(QColor("#02131a"));
        QPainter p(&image);p.setRenderHint(QPainter::Antialiasing);p.setFont(font(12,true));p.setPen(Qt::white);
        p.drawText(QRect(8,2,1080,18),"LAYOUT TEST ONLY / SYNTHETIC VALUES / NO MINING RESULT");
        const std::array<QString,7> values{"97%","24576 MiB","350","82","1,234,567.8","20.051","0.12345"};
        const std::array<QString,7> labels{"GPU","VRAM","W","°C","c/s","r","b/d"};
        for(int cardIndex=0;cardIndex<2;++cardIndex){
            const QRectF card(8+cardIndex*548,25,536,Height);
            QHash<QString,QColor> palette;
            const QColor accent=HorizonDeviceVisuals::identityColor(palette,QStringLiteral("fixture-device-%1").arg(cardIndex),QStringLiteral("GPU"));
            HorizonDeviceVisuals::frame(p,card,accent,true);
            const std::array<QColor,7> colors{accent,HorizonDeviceVisuals::vramColor(),HorizonDeviceVisuals::powerColor(),
                HorizonDeviceVisuals::temperatureColor(82),HorizonDeviceVisuals::rateColor(),HorizonDeviceVisuals::prpColor(),
                HorizonDeviceVisuals::yieldColor()};
            p.setFont(font(12,true));p.drawText(card.adjusted(12,6,-12,-6),Qt::AlignTop,cardIndex?"FIXTURE GPU B / NOT LIVE":"FIXTURE GPU A / NOT LIVE");
            for(int i=0;i<7;++i){
                const auto g=gauge(card,i,7);
                const double fraction=i==4?rateFraction(1234567.8):.75;
                HorizonDeviceVisuals::gauge(p,g.ring.center(),Radius,fraction,colors[i],compact(values[i]),labels[i],g.label.width(),-3.,8);
            }
            p.setFont(font(12));p.setPen(QColor("#adced4"));
            const std::array<QString,2> details{"A 114 · R 0 · S 0 · E 0 · Throttle NONE","1128 bits · Q0 750K c/s · PRP 1.45M /s"};
            for(int i=0;i<2;++i)p.drawText(QRectF(card.left()+12,card.top()+DetailTop+i*DetailLineHeight,card.width()-24,19),Qt::AlignLeft|Qt::AlignVCenter,details[i]);
        }
        p.end();check(image.save(QString::fromLocal8Bit(argv[1])));
        QImage measured(1120,350,QImage::Format_ARGB32_Premultiplied);measured.fill(QColor("#02131a"));
        QPainter yp(&measured);yp.setFont(font(13,true));yp.setPen(Qt::white);
        yp.drawText(QRectF(8,0,1100,25),Qt::AlignVCenter,"R082 PANEL QA · SYNTHETIC DISPLAY ONLY · NOT THE WIZZ UI");
        RiecoinMeasuredYield::Snapshot fixture;
        for(int q=0;q<3;++q)for(int w=0;w<4;++w)for(int s=1;s<3;++s)fixture.cells[s][q][w]={quint64(1+q+w*10),true,w<2};
        HorizonMeasuredYieldPanel::draw(yp,QRectF(8,30,500,300),QColor("#69efc5"),fixture);
        HorizonMeasuredYieldPanel::draw(yp,QRectF(520,30,290,300),QColor("#7fd8ff"),{}, {"C1","C2","BT"},"Primecoin C1 / C2 / bi-twin","N/D · source not connected");
        HorizonMeasuredYieldPanel::draw(yp,QRectF(822,30,290,300),QColor("#ffad4a"),{}, {"GAPS"},"Gapcoin gaps · no Riecoin Qn","N/D · source not connected");
        yp.end();check(measured.save(QString::fromLocal8Bit(argv[1])+".yield-panels.png"));
        primecoin.resize(1280,920);tabs->setCurrentIndex(0);primecoin.show();app.processEvents();
        check(primecoin.grab().save(QString::fromLocal8Bit(argv[1])+".primecoin.png"));
    }
    std::printf("Riecoin card layout: %u checks PASS\n",checks);return 0;
}
