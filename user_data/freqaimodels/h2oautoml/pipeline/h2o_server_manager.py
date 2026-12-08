"""
H2O Server Manager for lifecycle management.

Handles initialization, configuration, and shutdown of the H2O server instance
required for H2O AutoML operations.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class H2OServerManager:
    """
    Manages H2O server lifecycle.
    
    H2O requires a Java-based server to be running before any operations can be performed.
    This class handles:
    - Server initialization with custom memory and thread settings
    - Connection verification
    - Graceful shutdown
    - Error handling for server issues
    """
    
    _server_initialized = False
    
    @staticmethod
    def initialize(
        max_mem_size: str = "4G",
        nthreads: int = -1,
        strict_version_check: bool = False,
        **kwargs
    ) -> None:
        """
        Start H2O server if not already running.
        
        Args:
            max_mem_size: Maximum memory for H2O (e.g., "4G", "8G"). Default is 4G.
            nthreads: Number of threads to use. -1 means use all available cores.
            strict_version_check: Whether to enforce strict version checking.
            **kwargs: Additional parameters passed to h2o.init()
        
        Raises:
            RuntimeError: If H2O server fails to initialize.
        """
        try:
            import h2o
            
            if H2OServerManager.is_running():
                logger.info("H2O server already running")
                return
            
            logger.info(f"Initializing H2O server with max_mem_size={max_mem_size}, nthreads={nthreads}")
            
            h2o.init(
                max_mem_size=max_mem_size,
                nthreads=nthreads,
                strict_version_check=strict_version_check,
                **kwargs
            )
            
            H2OServerManager._server_initialized = True
            logger.info("H2O server initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize H2O server: {str(e)}")
            raise RuntimeError(f"H2O server initialization failed: {str(e)}")
    
    @staticmethod
    def is_running() -> bool:
        """
        Check if H2O server is currently running.
        
        Returns:
            True if server is running and responsive, False otherwise.
        """
        try:
            import h2o
            connection = h2o.connection()
            return connection is not None
        except Exception:
            return False
    
    @staticmethod
    def shutdown() -> None:
        """
        Shutdown H2O server gracefully.
        
        Note: This will close all H2O connections and clear all in-memory data.
        Use with caution in production environments.
        """
        try:
            import h2o
            
            if not H2OServerManager.is_running():
                logger.info("H2O server not running, nothing to shutdown")
                return
            
            logger.info("Shutting down H2O server")
            h2o.cluster().shutdown()
            H2OServerManager._server_initialized = False
            logger.info("H2O server shutdown complete")
            
        except Exception as e:
            logger.warning(f"Error during H2O server shutdown: {str(e)}")
    
    @staticmethod
    def get_cluster_info() -> Optional[dict]:
        """
        Get H2O cluster information.
        
        Returns:
            Dictionary with cluster info, or None if not running.
        """
        try:
            import h2o
            
            if not H2OServerManager.is_running():
                return None
            
            cluster = h2o.cluster()
            return {
                "version": cluster.version,
                "cloud_size": cluster.cloud_size,
                "cloud_healthy": cluster.cloud_healthy,
                "free_mem": cluster.free_mem,
                "total_threads": cluster.nthreads,
            }
        except Exception as e:
            logger.error(f"Failed to get cluster info: {str(e)}")
            return None
