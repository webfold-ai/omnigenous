use solana_toolbox_endpoint::ToolboxEndpoint;
use solana_toolbox_endpoint::ToolboxEndpointLoggerPrinter;
use solana_toolbox_endpoint::toolbox_endpoint_program_test_builtin_program_anchor;

pub async fn create_memnet_endpoint() -> ToolboxEndpoint {
    let mut endpoint =
        ToolboxEndpoint::new_program_test_with_builtin_programs(&[
            toolbox_endpoint_program_test_builtin_program_anchor!(
                "webtrain_solana_authorizer",
                webtrain_solana_authorizer::ID,
                webtrain_solana_authorizer::entry
            ),
            toolbox_endpoint_program_test_builtin_program_anchor!(
                "webtrain_solana_coordinator",
                webtrain_solana_coordinator::ID,
                webtrain_solana_coordinator::entry
            ),
            toolbox_endpoint_program_test_builtin_program_anchor!(
                "webtrain_solana_treasurer",
                webtrain_solana_treasurer::ID,
                webtrain_solana_treasurer::entry
            ),
            toolbox_endpoint_program_test_builtin_program_anchor!(
                "webtrain_solana_mining_pool",
                webtrain_solana_mining_pool::ID,
                webtrain_solana_mining_pool::entry
            ),
            toolbox_endpoint_program_test_builtin_program_anchor!(
                "webtrain_solana_distributor",
                webtrain_solana_distributor::ID,
                webtrain_solana_distributor::entry
            ),
        ])
        .await;
    endpoint.add_logger(Box::new(ToolboxEndpointLoggerPrinter::default()));
    endpoint
}
