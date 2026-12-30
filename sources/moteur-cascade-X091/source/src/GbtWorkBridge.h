#ifndef GAPMINER_GBT_WORK_BRIDGE_H
#define GAPMINER_GBT_WORK_BRIDGE_H

#include <string>

class BlockHeader;

namespace GbtWorkBridge {

bool enabled();
void initialize(const std::string& userpass, const std::string& url, int timeout_seconds);
BlockHeader* request_work();
bool submit_work(BlockHeader& header);
// The submitter is single-threaded; inspect this only on its calling thread.
const std::string& last_submit_response();

}

#endif
