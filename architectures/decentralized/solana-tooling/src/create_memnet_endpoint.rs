use solana_toolbox_endpoint::ToolboxEndpoint;
use solana_toolbox_endpoint::ToolboxEndpointLoggerPrinter;
use solana_toolbox_endpoint::toolbox_endpoint_program_test_builtin_program_anchor;

pub async fn create_memnet_endpoint() -> ToolboxEndpoint {
    let mut endpoint =
        ToolboxEndpoint::new_program_test_with_builtin_programs(&[
            toolbox_endpoint_program_test_builtin_program_anchor!(
                "peregrine_solana_authorizer",
                peregrine_solana_authorizer::ID,
                peregrine_solana_authorizer::entry
            ),
            toolbox_endpoint_program_test_builtin_program_anchor!(
                "peregrine_solana_coordinator",
                peregrine_solana_coordinator::ID,
                peregrine_solana_coordinator::entry
            ),
            toolbox_endpoint_program_test_builtin_program_anchor!(
                "peregrine_solana_treasurer",
                peregrine_solana_treasurer::ID,
                peregrine_solana_treasurer::entry
            ),
            toolbox_endpoint_program_test_builtin_program_anchor!(
                "peregrine_solana_mining_pool",
                peregrine_solana_mining_pool::ID,
                peregrine_solana_mining_pool::entry
            ),
            toolbox_endpoint_program_test_builtin_program_anchor!(
                "peregrine_solana_distributor",
                peregrine_solana_distributor::ID,
                peregrine_solana_distributor::entry
            ),
        ])
        .await;
    endpoint.add_logger(Box::new(ToolboxEndpointLoggerPrinter::default()));
    endpoint
}
