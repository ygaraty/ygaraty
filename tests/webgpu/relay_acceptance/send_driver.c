// Exercise the production C sender without loading model weights.
#define main contributor_main
#include "agent.c"
#undef main

int main(int argc, char **argv) {
    check(argc == 2, "expected test link");
    J *config = json_tokener_parse("{\"hidden\":2304}");
    J *split = json_tokener_parse("{\"range\":[0,18],\"hidden\":9216}");
    check(activation_width(split, config) == 4 * 2304, "truncated Inkling streams");
    json_object_object_del(split, "hidden");
    check(activation_width(split, config) == 2304, "legacy stage width");
    json_object_put(split);
    json_object_put(config);
    connect_to(argv[1]);
    strcpy(worker, "a");
    J *meta = json_tokener_parse("{\"epoch\":0,\"conv\":0,\"generation\":1}");
    const unsigned char activation[] = {0, 42, 255};
    Reply r = send_output("hidden", meta, activation, sizeof(activation));
    release(&r);
    check(report_token(41, meta, 1), "expected continue");
    check(!report_token(42, meta, 1), "expected stop");
    json_object_put(meta);
    curl_easy_cleanup(http);
    curl_slist_free_all(headers);
    return 0;
}
