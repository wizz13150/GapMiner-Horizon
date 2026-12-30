#pragma once
#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonObject>
#include <QThread>
#include <QMetaObject>
#include <sqlite3.h>
#include <atomic>
#include <functional>

// Read-only view over the observer/common-engine event store. Writes and scans
// never run in paint or on the UI thread. A result is an observed candidate,
// not an inferred ACK. Exact events remain in SQLite; only display is binned.
class PrimecoinHistory final : public QObject {
public:
    struct Frame {QJsonArray points;qint64 first{},last{},count{};int maxLength{11};QString error;};
    explicit PrimecoinHistory(QObject* parent):QObject(parent) {
        m_worker=new QObject;m_worker->moveToThread(&m_thread);
        connect(&m_thread,&QThread::finished,m_worker,&QObject::deleteLater);m_thread.start();
    }
    ~PrimecoinHistory(){m_stopping=true;m_thread.quit();m_thread.wait();}
    void query(qint64 left,qint64 right,int pixels,QString run,std::function<void(Frame)> done) {
        if(m_busy)return;m_busy=true;
        QString telemetry=qEnvironmentVariable("GAPMINER_PRIMECOIN_TELEMETRY");
        if(telemetry.isEmpty())telemetry=QDir(QCoreApplication::applicationDirPath()).filePath("state/primecoin/telemetry.json");
        const auto path=QFileInfo(telemetry).dir().filePath("history.sqlite").toUtf8();
        QMetaObject::invokeMethod(m_worker,[this,path,left,right,pixels,run,done=std::move(done)] {
            Frame frame;sqlite3* db=nullptr;
            if(sqlite3_open_v2(path.constData(),&db,SQLITE_OPEN_READONLY,nullptr)!=SQLITE_OK)frame.error="History not ready";
            else {
                sqlite3_busy_timeout(db,100);
                sqlite3_stmt* st=nullptr;
                const char* summary="SELECT min(utc),max(utc),count(*),max(length) FROM chain_events WHERE (?1='' OR run=?1)";
                if(sqlite3_prepare_v2(db,summary,-1,&st,nullptr)==SQLITE_OK) {
                    auto r=run.toUtf8();sqlite3_bind_text(st,1,r.constData(),r.size(),SQLITE_TRANSIENT);
                    if(sqlite3_step(st)==SQLITE_ROW){frame.first=sqlite3_column_int64(st,0);frame.last=sqlite3_column_int64(st,1);frame.count=sqlite3_column_int64(st,2);frame.maxLength=std::max(11,sqlite3_column_int(st,3));}
                } else frame.error=QString::fromUtf8(sqlite3_errmsg(db));
                sqlite3_finalize(st);st=nullptr;
                const auto start=left?left:std::min(frame.first,right-1000);
                const auto step=std::max<qint64>(1,(right-start)/std::clamp(pixels,1,2048));
                const char* sql="SELECT min(utc),length,type,count(*),min(run),min(id),max(utc) FROM chain_events WHERE utc>=?1 AND utc<=?2 AND (?3='' OR run=?3) GROUP BY ((utc-?1)/?4),length,type ORDER BY min(utc)";
                if(sqlite3_prepare_v2(db,sql,-1,&st,nullptr)==SQLITE_OK) {
                    auto r=run.toUtf8();sqlite3_bind_int64(st,1,start);sqlite3_bind_int64(st,2,right);sqlite3_bind_text(st,3,r.constData(),r.size(),SQLITE_TRANSIENT);sqlite3_bind_int64(st,4,step);
                    int rc;while(!m_stopping&&(rc=sqlite3_step(st))==SQLITE_ROW) {
                        frame.points.append(QJsonArray{double(sqlite3_column_int64(st,0)),sqlite3_column_int(st,1),sqlite3_column_int(st,2),double(sqlite3_column_int64(st,3)),QString::fromUtf8(reinterpret_cast<const char*>(sqlite3_column_text(st,4))),double(sqlite3_column_int64(st,5)),double(sqlite3_column_int64(st,6))});
                    }
                    if(!m_stopping&&rc!=SQLITE_DONE)frame.error=QString::fromUtf8(sqlite3_errmsg(db));
                }else frame.error=QString::fromUtf8(sqlite3_errmsg(db));
                sqlite3_finalize(st);
            }
            if(db)sqlite3_close(db);
            if(!m_stopping)QMetaObject::invokeMethod(this,[this,frame=std::move(frame),done]{m_busy=false;done(frame);},Qt::QueuedConnection);
        },Qt::QueuedConnection);
    }
private:
    QObject* m_worker{};QThread m_thread;bool m_busy{};std::atomic_bool m_stopping{};
};
